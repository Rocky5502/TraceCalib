"""Run the authorized one-time sealed RQ1 TEST evaluation.

The command is fail-closed if its output directory already exists. Model fitting
and calibration are impossible here: only a frozen JSON parameter bundle is
accepted, and only rows assigned to TEST are scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tracecalib.evaluation.metrics import binary_metrics


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    positive = values >= 0
    result = np.empty_like(values, dtype=float)
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def predict_frozen(rows: pd.DataFrame, parameters: dict) -> np.ndarray:
    fields = parameters["feature_fields"]
    values = rows[fields].to_numpy(dtype=float)
    mean = np.asarray(parameters["scaler_mean"], dtype=float)
    scale = np.asarray(parameters["scaler_scale"], dtype=float)
    coef = np.asarray(parameters["estimator_coef"], dtype=float)
    standardized = (values - mean) / scale
    raw = standardized @ coef + float(parameters["estimator_intercept"])
    calibrated = raw * float(parameters["calibrator_coef"]) + float(parameters["calibrator_intercept"])
    return _sigmoid(calibrated)


def _metric_dict(frame: pd.DataFrame) -> dict[str, float | int]:
    metrics = binary_metrics(frame["failure"], frame["failure_probability"])
    return {
        "n": metrics.n, "auroc": metrics.auroc, "auprc": metrics.auprc,
        "brier": metrics.brier, "nll": metrics.nll, "ece": metrics.ece,
        "ace": metrics.ace,
    }


def _repository_bootstrap(frame: pd.DataFrame, *, seed: int, resamples: int = 2000) -> dict:
    repositories = sorted(frame["repository"].unique())
    groups = {name: frame[frame["repository"] == name] for name in repositories}
    generator = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {name: [] for name in ("auroc", "auprc", "brier", "nll", "ece", "ace")}
    for _ in range(resamples):
        selected = generator.choice(repositories, size=len(repositories), replace=True)
        sample = pd.concat([groups[name] for name in selected], ignore_index=True)
        if sample["failure"].nunique() != 2:
            continue
        values = _metric_dict(sample)
        for name in draws:
            draws[name].append(float(values[name]))
    if min(map(len, draws.values())) < max(100, resamples // 2):
        raise ValueError("too few valid repository-bootstrap replicates")
    return {
        name: {
            "lower": float(np.quantile(values, 0.025)),
            "upper": float(np.quantile(values, 0.975)),
            "valid_resamples": len(values),
        }
        for name, values in draws.items()
    }


def run(args: argparse.Namespace) -> dict:
    if args.out_dir.exists():
        raise FileExistsError("one-time sealed TEST output directory already exists")
    authorization = json.loads(args.authorization.read_text(encoding="utf-8"))
    if authorization.get("scope") != "one-time sealed TEST evaluation under the frozen TraceCalib-SE protocol":
        raise ValueError("sealed TEST authorization scope mismatch")
    if authorization.get("test_outcomes_opened_at_authorization_record") is not False:
        raise ValueError("authorization record is not a pre-open record")
    bundle = json.loads(args.models.read_text(encoding="utf-8"))
    if bundle.get("status") != "FROZEN_TRAIN_FIT_CALIBRATION_CALIBRATED":
        raise ValueError("RQ1 models are not frozen")
    features = pd.read_parquet(args.features)
    test_features = features[features["partition"] == "test"].copy()
    if test_features.empty or test_features["run_id"].nunique() != 143:
        raise ValueError("expected exactly 143 accepted TEST feature runs")
    if test_features.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("duplicate TEST run/checkpoint rows")

    accepted = json.loads(args.accepted_manifest.read_text(encoding="utf-8"))
    accepted_ids = set(accepted["run_ids"])
    test_ids = sorted(set(test_features["run_id"]))
    if not set(test_ids).issubset(accepted_ids):
        raise ValueError("TEST feature run is not in the frozen accepted manifest")

    outcomes = []
    outcome_hash_material = []
    for run_id in test_ids:
        summary_path = args.runs_root / run_id / "evaluation" / "summary.json"
        summary_bytes = summary_path.read_bytes()
        summary = json.loads(summary_bytes)
        outcomes.append({"run_id": run_id, "resolved": bool(summary.get("resolved"))})
        outcome_hash_material.append(f"{run_id}:{hashlib.sha256(summary_bytes).hexdigest()}")
    outcome_frame = pd.DataFrame(outcomes)
    if len(outcome_frame) != 143 or outcome_frame["run_id"].duplicated().any():
        raise ValueError("sealed TEST outcome census is incomplete or duplicated")

    scored_rows = []
    metric_rows = []
    for method, checkpoints in bundle["models"].items():
        for checkpoint_text, parameters in checkpoints.items():
            checkpoint = float(checkpoint_text)
            rows = test_features[test_features["checkpoint"].astype(float) == checkpoint].copy()
            rows["failure_probability"] = predict_frozen(rows, parameters)
            rows = rows.merge(outcome_frame, on="run_id", validate="one_to_one")
            rows["failure"] = (~rows["resolved"].astype(bool)).astype(int)
            rows["method"] = method
            scored_rows.append(rows[[
                "run_id", "task_id", "repository", "model_id", "agent_id", "condition",
                "seed", "checkpoint", "method", "failure_probability", "failure", "resolved",
            ]])
            point = _metric_dict(rows)
            intervals = _repository_bootstrap(rows, seed=20260825 + int(checkpoint * 100))
            metric_rows.append({
                "method": method, "checkpoint": checkpoint, **point,
                **{
                    f"{metric}_{bound}": interval[bound]
                    for metric, interval in intervals.items()
                    for bound in ("lower", "upper")
                },
                "bootstrap_resamples": min(item["valid_resamples"] for item in intervals.values()),
            })

    predictions = pd.concat(scored_rows, ignore_index=True)
    metrics = pd.DataFrame(metric_rows).sort_values(["checkpoint", "method"]).reset_index(drop=True)
    args.out_dir.mkdir(parents=True)
    outcome_path = args.out_dir / "sealed_test_outcomes.parquet"
    prediction_path = args.out_dir / "rq1_test_predictions.parquet"
    metric_path = args.out_dir / "rq1_test_metrics.csv"
    outcome_frame.to_parquet(outcome_path, index=False)
    predictions.to_parquet(prediction_path, index=False)
    metrics.to_csv(metric_path, index=False)
    audit = {
        "schema_version": "one-time-sealed-test-rq1-audit-v1",
        "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SEALED_TEST_EVALUATED_ONCE",
        "authorization_sha256": _sha256(args.authorization),
        "models_sha256": _sha256(args.models),
        "features_sha256": _sha256(args.features),
        "accepted_manifest_sha256": _sha256(args.accepted_manifest),
        "sealed_outcome_census_sha256": hashlib.sha256("\n".join(outcome_hash_material).encode()).hexdigest(),
        "test_runs": len(outcome_frame),
        "test_tasks": int(test_features["task_id"].nunique()),
        "test_repositories": int(test_features["repository"].nunique()),
        "resolved": int(outcome_frame["resolved"].sum()),
        "valid_agent_failures": int((~outcome_frame["resolved"]).sum()),
        "methods": len(bundle["models"]),
        "checkpoints": 4,
        "prediction_rows": len(predictions),
        "fit_or_calibration_performed": False,
        "retuning_performed": False,
        "outputs": {
            "outcomes": {"path": str(outcome_path), "sha256": _sha256(outcome_path)},
            "predictions": {"path": str(prediction_path), "sha256": _sha256(prediction_path)},
            "metrics": {"path": str(metric_path), "sha256": _sha256(metric_path)},
        },
    }
    audit_path = args.out_dir / "AUDIT.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--accepted-manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    audit = run(parser.parse_args())
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
