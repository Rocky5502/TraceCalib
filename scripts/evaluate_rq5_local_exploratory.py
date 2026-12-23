"""Evaluate the authorized exploratory local RQ5 predictions without retuning."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from tracecalib.evaluation.metrics import expected_calibration_error


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metric(y: np.ndarray, p: np.ndarray, name: str) -> float:
    if name == "brier":
        return float(brier_score_loss(y, p))
    if name == "ece":
        return float(expected_calibration_error(y, p))
    if len(np.unique(y)) < 2:
        return float("nan")
    if name == "auroc":
        return float(roc_auc_score(y, p))
    if name == "auprc":
        return float(average_precision_score(y, p))
    raise ValueError(f"unknown metric: {name}")


def _interval(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    seed: int,
    resamples: int,
) -> tuple[float | None, float | None, int]:
    point = float(statistic(frame))
    if not np.isfinite(point):
        return None, None, 0
    groups = [group.copy() for _, group in frame.groupby("repository", sort=True)]
    generator = np.random.default_rng(seed)
    draws: list[float] = []
    attempts = 0
    while len(draws) < resamples and attempts < resamples * 20:
        selected = generator.integers(0, len(groups), size=len(groups))
        sample = pd.concat([groups[index] for index in selected], ignore_index=True)
        value = float(statistic(sample))
        if np.isfinite(value):
            draws.append(value)
        attempts += 1
    if not draws:
        return None, None, 0
    lower, upper = np.quantile(np.asarray(draws), [0.025, 0.975])
    return float(lower), float(upper), len(draws)


def evaluate(
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    features: pd.DataFrame,
    *,
    resamples: int = 2_000,
    seed: int = 20260825,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if predictions.duplicated(["run_id", "checkpoint", "evaluation_mode"]).any():
        raise ValueError("duplicate RQ5 exploratory predictions")
    if set(predictions["evaluation_mode"].astype(str)) != {"held_out", "in_family"}:
        raise ValueError("unexpected RQ5 exploratory evaluation modes")
    if outcomes.duplicated("run_id").any() or set(outcomes.columns) != {"run_id", "resolved"}:
        raise ValueError("sealed outcome table has an invalid contract")
    identity = features[
        features["partition"].astype(str).eq("test")
        & features["checkpoint"].astype(float).eq(1.0)
    ][["run_id", "repository"]].copy()
    if identity["run_id"].duplicated().any():
        raise ValueError("duplicate TEST feature identities")
    joined = predictions.merge(identity, on="run_id", validate="many_to_one")
    joined = joined.merge(outcomes, on="run_id", validate="many_to_one")
    if len(joined) != len(predictions):
        raise ValueError("not every RQ5 prediction matched a sealed outcome")
    if not joined["target_model"].eq(joined["model_family"]).all():
        raise ValueError("RQ5 target family differs from the frozen feature identity")
    joined["failure"] = (~joined["resolved"].astype(bool)).astype(int)

    metrics: list[dict[str, Any]] = []
    for keys, group in joined.groupby(
        ["target_model", "checkpoint", "evaluation_mode"], sort=True
    ):
        y = group["failure"].to_numpy(dtype=int)
        p = group["risk_score"].to_numpy(dtype=float)
        row: dict[str, Any] = {
            "target_model": keys[0],
            "checkpoint": float(keys[1]),
            "evaluation_mode": keys[2],
            "valid_n": len(group),
            "failures": int(y.sum()),
            "resolved": int((1 - y).sum()),
        }
        for name in ("auroc", "auprc", "brier", "ece"):
            row[name] = _metric(y, p, name)
        metrics.append(row)
    metric_frame = pd.DataFrame(metrics)

    comparisons: list[dict[str, Any]] = []
    for (model, checkpoint), group in joined.groupby(["target_model", "checkpoint"], sort=True):
        wide = group.pivot(
            index=["run_id", "repository", "failure"],
            columns="evaluation_mode",
            values="risk_score",
        ).reset_index()
        if wide[["held_out", "in_family"]].isna().any().any():
            raise ValueError("RQ5 comparison is not paired")

        def difference(sample: pd.DataFrame, metric: str) -> float:
            y = sample["failure"].to_numpy(dtype=int)
            return _metric(y, sample["held_out"].to_numpy(float), metric) - _metric(
                y, sample["in_family"].to_numpy(float), metric
            )

        def retention(sample: pd.DataFrame) -> float:
            y = sample["failure"].to_numpy(dtype=int)
            held = _metric(y, sample["held_out"].to_numpy(float), "auroc")
            reference = _metric(y, sample["in_family"].to_numpy(float), "auroc")
            return held / reference if np.isfinite(held) and reference > 0 else float("nan")

        row = {
            "target_model": model,
            "checkpoint": float(checkpoint),
            "valid_n": len(wide),
            "repository_count": int(wide["repository"].nunique()),
            "auroc_retention": retention(wide),
            "brier_delta": difference(wide, "brier"),
            "ece_delta": difference(wide, "ece"),
        }
        stats = {
            "auroc_retention": retention,
            "brier_delta": lambda sample: difference(sample, "brier"),
            "ece_delta": lambda sample: difference(sample, "ece"),
        }
        for offset, (name, statistic) in enumerate(stats.items()):
            low, high, valid = _interval(
                wide,
                statistic,
                seed=seed + offset + int(float(checkpoint) * 1000),
                resamples=resamples,
            )
            row[f"{name}_ci_low"] = low
            row[f"{name}_ci_high"] = high
            row[f"{name}_valid_bootstrap"] = valid
        comparisons.append(row)
    return metric_frame, pd.DataFrame(comparisons)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2_000)
    args = parser.parse_args()
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    if bundle.get("status") != "FROZEN_TRAIN_CAL_ONLY_EXPLORATORY":
        raise ValueError("RQ5 exploratory bundle is not frozen")
    if bundle.get("confirmatory_non_inferiority_claim_allowed") is not False:
        raise ValueError("confirmatory non-inferiority must remain disabled")
    metrics, comparisons = evaluate(
        pd.read_parquet(args.predictions),
        pd.read_parquet(args.outcomes),
        pd.read_parquet(args.features),
        resamples=args.resamples,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out_dir / "local_exploratory_metrics.csv", index=False)
    comparisons.to_csv(args.out_dir / "local_exploratory_comparisons.csv", index=False)
    audit = {
        "schema_version": "rq5-local-exploratory-analysis-v1",
        "status": "PASS_EXPLORATORY_DESCRIPTIVE",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "confirmatory_non_inferiority_claim": False,
        "non_inferiority_margin": None,
        "refit_or_recalibration_performed": False,
        "prediction_rows": len(pd.read_parquet(args.predictions)),
        "metric_rows": len(metrics),
        "comparison_rows": len(comparisons),
        "bootstrap_resamples_requested": args.resamples,
        "inputs": {
            "predictions": _sha256(args.predictions),
            "outcomes": _sha256(args.outcomes),
            "features": _sha256(args.features),
            "bundle": _sha256(args.bundle),
        },
        "outputs": {
            "metrics": _sha256(args.out_dir / "local_exploratory_metrics.csv"),
            "comparisons": _sha256(args.out_dir / "local_exploratory_comparisons.csv"),
        },
        "limitation": (
            "Only five of 143 TEST runs resolved. Family-specific AUROC is not estimable when a "
            "family has a single outcome class; intervals are exploratory and repository-grouped."
        ),
    }
    (args.out_dir / "AUDIT.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": audit["status"], "rows": len(metrics)}))


if __name__ == "__main__":
    main()
