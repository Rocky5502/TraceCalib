"""Run prespecified paired RQ1 comparisons on immutable sealed-TEST predictions.

This script is deliberately post-fit: it reads only the committed prediction
artifact, compares TraceCalib-SE with every frozen baseline, and never selects,
fits, calibrates, or tunes a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from tracecalib.evaluation.statistics import holm_adjust

TRACE_METHOD = "tracecalib_se"
PRIMARY_CHECKPOINT = 0.50
CHECKPOINTS = (0.25, 0.50, 0.75, 1.00)
RESAMPLES = 2_000
SEED = 20261004


@dataclass(frozen=True)
class Comparison:
    checkpoint: float
    baseline: str
    metric: str
    trace_value: float
    baseline_value: float
    improvement: float
    lower: float
    upper: float
    raw_p: float
    adjusted_p: float | None
    repository_count: int
    run_count: int
    bootstrap_resamples: int
    bootstrap_attempts: int
    randomizations: int
    primary_family: bool


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metric(metric: str, outcomes: np.ndarray, scores: np.ndarray) -> float:
    if metric == "auroc":
        if np.unique(outcomes).size != 2:
            raise ValueError("AUROC requires both outcome classes")
        return float(roc_auc_score(outcomes, scores))
    if metric == "brier":
        return float(brier_score_loss(outcomes, scores))
    raise ValueError(f"unsupported metric: {metric}")


def _improvement(
    metric: str,
    outcomes: np.ndarray,
    trace: np.ndarray,
    baseline: np.ndarray,
) -> float:
    trace_value = _metric(metric, outcomes, trace)
    baseline_value = _metric(metric, outcomes, baseline)
    return trace_value - baseline_value if metric == "auroc" else baseline_value - trace_value


def _paired_frame(predictions: pd.DataFrame, checkpoint: float, baseline: str) -> pd.DataFrame:
    selected = predictions.loc[
        np.isclose(predictions["checkpoint"].astype(float), checkpoint)
        & predictions["method"].isin([TRACE_METHOD, baseline])
    ].copy()
    identity = ["run_id", "task_id", "repository", "failure"]
    if selected.duplicated(identity + ["method"]).any():
        raise ValueError("duplicate method prediction at the paired run grain")
    wide = selected.pivot(
        index=identity, columns="method", values="failure_probability"
    ).reset_index()
    incomplete = wide[[TRACE_METHOD, baseline]].isna().any().any()
    if TRACE_METHOD not in wide or baseline not in wide or incomplete:
        raise ValueError(f"incomplete paired predictions for {baseline} at {checkpoint}")
    return wide


def _cluster_bootstrap(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float, int]:
    groups = [group.copy() for _, group in frame.groupby("repository", sort=True)]
    generator = np.random.default_rng(seed)
    draws: list[float] = []
    attempts = 0
    maximum_attempts = resamples * 20
    while len(draws) < resamples and attempts < maximum_attempts:
        attempts += 1
        chosen = generator.integers(0, len(groups), size=len(groups))
        sample = pd.concat([groups[index] for index in chosen], ignore_index=True)
        try:
            value = float(statistic(sample))
        except ValueError:
            continue
        if np.isfinite(value):
            draws.append(value)
    if len(draws) != resamples:
        raise ValueError(f"only {len(draws)} valid bootstrap draws after {attempts} attempts")
    lower, upper = np.quantile(np.asarray(draws), [0.025, 0.975])
    return float(lower), float(upper), attempts


def _exact_repository_swap_p(frame: pd.DataFrame, metric: str) -> tuple[float, int]:
    repositories = sorted(frame["repository"].unique())
    outcomes = frame["failure"].to_numpy(dtype=int)
    trace = frame[TRACE_METHOD].to_numpy(dtype=float)
    baseline = frame["baseline_score"].to_numpy(dtype=float)
    observed = _improvement(metric, outcomes, trace, baseline)
    statistics: list[float] = []
    repository_values = frame["repository"].to_numpy()
    for swaps in product((False, True), repeat=len(repositories)):
        permuted_trace = trace.copy()
        permuted_baseline = baseline.copy()
        for repository, swap in zip(repositories, swaps, strict=True):
            if not swap:
                continue
            mask = repository_values == repository
            permuted_trace[mask], permuted_baseline[mask] = (
                baseline[mask],
                trace[mask],
            )
        statistics.append(_improvement(metric, outcomes, permuted_trace, permuted_baseline))
    values = np.asarray(statistics)
    tolerance = 1e-12
    p_value = float(np.mean(np.abs(values) >= abs(observed) - tolerance))
    return p_value, len(statistics)


def _compare(
    predictions: pd.DataFrame,
    checkpoint: float,
    baseline: str,
    metric: str,
    *,
    resamples: int,
    seed: int,
) -> Comparison:
    frame = _paired_frame(predictions, checkpoint, baseline).rename(
        columns={baseline: "baseline_score"}
    )
    outcomes = frame["failure"].to_numpy(dtype=int)
    trace = frame[TRACE_METHOD].to_numpy(dtype=float)
    baseline_scores = frame["baseline_score"].to_numpy(dtype=float)
    trace_value = _metric(metric, outcomes, trace)
    baseline_value = _metric(metric, outcomes, baseline_scores)

    def statistic(sample: pd.DataFrame) -> float:
        return _improvement(
            metric,
            sample["failure"].to_numpy(dtype=int),
            sample[TRACE_METHOD].to_numpy(dtype=float),
            sample["baseline_score"].to_numpy(dtype=float),
        )

    improvement = statistic(frame)
    lower, upper, attempts = _cluster_bootstrap(
        frame,
        statistic,
        resamples=resamples,
        seed=seed,
    )
    p_value, randomizations = _exact_repository_swap_p(frame, metric)
    return Comparison(
        checkpoint=checkpoint,
        baseline=baseline,
        metric=metric,
        trace_value=trace_value,
        baseline_value=baseline_value,
        improvement=improvement,
        lower=lower,
        upper=upper,
        raw_p=p_value,
        adjusted_p=None,
        repository_count=int(frame["repository"].nunique()),
        run_count=len(frame),
        bootstrap_resamples=resamples,
        bootstrap_attempts=attempts,
        randomizations=randomizations,
        primary_family=np.isclose(checkpoint, PRIMARY_CHECKPOINT),
    )


def analyze(
    predictions_path: Path,
    output_dir: Path,
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    predictions = pd.read_parquet(predictions_path)
    required = {
        "run_id",
        "task_id",
        "repository",
        "checkpoint",
        "method",
        "failure_probability",
        "failure",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"prediction artifact missing columns: {sorted(missing)}")
    methods = sorted(set(predictions["method"]) - {TRACE_METHOD})
    if len(methods) != 6:
        raise ValueError(f"expected six frozen baselines, found {methods}")
    if set(predictions["failure"].unique()) != {0, 1}:
        raise ValueError("sealed TEST outcomes must contain both binary classes")

    comparisons: list[Comparison] = []
    for checkpoint_index, checkpoint in enumerate(CHECKPOINTS):
        for baseline_index, baseline in enumerate(methods):
            for metric_index, metric in enumerate(("auroc", "brier")):
                comparison_seed = seed + 100 * checkpoint_index + 10 * baseline_index + metric_index
                comparisons.append(
                    _compare(
                        predictions,
                        checkpoint,
                        baseline,
                        metric,
                        resamples=resamples,
                        seed=comparison_seed,
                    )
                )

    rows = [asdict(item) for item in comparisons]
    results = pd.DataFrame(rows)
    for metric in ("auroc", "brier"):
        mask = results["primary_family"] & (results["metric"] == metric)
        results.loc[mask, "adjusted_p"] = holm_adjust(results.loc[mask, "raw_p"])
    results["reject_holm_0_05"] = results["adjusted_p"].notna() & (results["adjusted_p"] < 0.05)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "rq1_confirmatory_comparisons.csv"
    results.to_csv(csv_path, index=False)
    metadata = {
        "status": "CONFIRMATORY_ANALYSIS_COMPLETE",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "prediction_artifact": str(predictions_path),
        "prediction_sha256": _sha256(predictions_path),
        "trace_method": TRACE_METHOD,
        "baselines": methods,
        "checkpoints": list(CHECKPOINTS),
        "primary_checkpoint": PRIMARY_CHECKPOINT,
        "primary_metrics": ["auroc", "brier"],
        "multiplicity": "Holm within each six-comparison primary-metric family",
        "confidence_interval": "repository-clustered percentile bootstrap",
        "randomization_test": "exact paired repository-level method-label swap",
        "repository_count": int(predictions["repository"].nunique()),
        "run_count": int(predictions["run_id"].nunique()),
        "bootstrap_resamples": resamples,
        "seed": seed,
        "test_predictions_reused_without_refit": True,
    }
    (output_dir / "rq1_confirmatory_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    primary = results[results["primary_family"]].sort_values(["metric", "baseline"])
    display_names = {
        "sample_disagreement": "Sample disagreement",
        "scalar_temporal_model": "Scalar temporal",
        "self_consistency": "Self-consistency",
        "token_likelihood_entropy": "Likelihood entropy",
        "trajectory_statistics": "Trajectory statistics",
        "verbal_confidence": "Verbal confidence",
    }
    latex_lines = [
        r"\begin{table}[t]",
        r"\caption{Prespecified paired RQ1 comparisons at 50\% trajectory progress. "
        r"Positive $\Delta$ favors \method. Intervals are 95\% repository-bootstrap "
        r"intervals; $p_{\mathrm{H}}$ is the Holm-adjusted exact repository-swap value.}",
        r"\label{tab:rq1-confirmatory}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Baseline & $\Delta$ AUROC [95\% CI] & $p_{\mathrm{H}}$ "
        r"& $\Delta$ Brier [95\% CI] & $p_{\mathrm{H}}$ \\",
        r"\midrule",
    ]
    for baseline in methods:
        baseline_rows = primary[primary["baseline"] == baseline].set_index("metric")
        auc = baseline_rows.loc["auroc"]
        brier = baseline_rows.loc["brier"]
        display_name = display_names.get(baseline, baseline.replace("_", " ").capitalize())
        latex_lines.append(
            f"{display_name} & {auc['improvement']:+.3f} "
            f"[{auc['lower']:+.3f}, {auc['upper']:+.3f}] & {auc['adjusted_p']:.3f} & "
            f"{brier['improvement']:+.3f} "
            f"[{brier['lower']:+.3f}, {brier['upper']:+.3f}] & "
            f"{brier['adjusted_p']:.3f} \\\\"
        )
    latex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{minipage}{\linewidth}\footnotesize",
            r"\textit{Note.} \method achieved AUROC 0.699 and Brier 0.041 at this "
            r"checkpoint. AUROC improvement is \method minus baseline; Brier improvement "
            r"is baseline minus \method. The test set contains 143 runs from four "
            r"repositories (five resolved, 138 failures).",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    (output_dir / "rq1_confirmatory.tex").write_text(
        "\n".join(latex_lines) + "\n", encoding="utf-8"
    )
    lines = [
        "# RQ1 confirmatory paired comparisons",
        "",
        "This analysis uses only the immutable one-time sealed-TEST prediction artifact. "
        "No model was selected, fitted, calibrated, or retuned.",
        "",
        "Positive improvement favors TraceCalib-SE: AUROC uses `TraceCalib - baseline`; "
        "Brier uses `baseline - TraceCalib`.",
        "",
        "## Primary checkpoint (50%)",
        "",
        "| Metric | Baseline | TraceCalib | Baseline value | "
        "Improvement (95% repository-bootstrap CI) | Exact cluster p | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in primary.iterrows():
        lines.append(
            f"| {row['metric']} | {row['baseline']} | {row['trace_value']:.3f} | "
            f"{row['baseline_value']:.3f} | {row['improvement']:+.3f} "
            f"({row['lower']:+.3f}, {row['upper']:+.3f}) | {row['raw_p']:.3f} | "
            f"{row['adjusted_p']:.3f} |"
        )
    rejected = int(primary["reject_holm_0_05"].sum())
    lines.extend(
        [
            "",
            f"Holm-adjusted rejections at alpha=0.05: **{rejected}/{len(primary)}** "
            "primary comparisons.",
            "With only four TEST repositories, the exact cluster randomization test has coarse "
            "resolution. Point estimates and clustered confidence intervals should therefore be "
            "reported alongside, not replaced by, dichotomous significance decisions.",
            "",
            "All other checkpoints in the CSV are prespecified secondary sensitivity analyses and "
            "do not receive confirmatory multiplicity-adjusted p-values.",
        ]
    )
    report_path = output_dir / "RQ1_CONFIRMATORY_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "status": metadata["status"],
        "comparisons": len(results),
        "primary_comparisons": len(primary),
        "holm_rejections": rejected,
        "report": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(
        json.dumps(
            analyze(
                args.predictions,
                args.output_dir,
                resamples=args.resamples,
                seed=args.seed,
            )
        )
    )


if __name__ == "__main__":
    main()
