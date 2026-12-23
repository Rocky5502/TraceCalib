"""Fit and freeze all prespecified RQ1 models using TRAIN/CAL only."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tracecalib.analysis.contracts import CHECKPOINTS, OUTCOME_FIELDS
from tracecalib.analysis.rq1_models import SCALAR_TEMPORAL_FEATURES, TRACECALIB_FEATURES


METHOD_FEATURES = {
    "verbal_confidence": ("uncertainty_mean_verbal_confidence",),
    "token_likelihood_entropy": (
        "uncertainty_mean_mean_token_logprob",
        "uncertainty_mean_mean_token_entropy",
    ),
    "self_consistency": ("uncertainty_mean_self_consistency",),
    "sample_disagreement": ("uncertainty_mean_sample_disagreement",),
    "trajectory_statistics": (
        "event_count", "unique_stage_count", "stage_transition_rate", "input_tokens",
        "output_tokens", "tool_error_fraction", "action_repeat_rate",
    ),
    "scalar_temporal_model": SCALAR_TEMPORAL_FEATURES,
    "tracecalib_se": TRACECALIB_FEATURES,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit_one(train: pd.DataFrame, calibration: pd.DataFrame, fields: tuple[str, ...], seed: int) -> dict:
    scaler = StandardScaler().fit(train[list(fields)])
    train_x = scaler.transform(train[list(fields)])
    cal_x = scaler.transform(calibration[list(fields)])
    estimator = LogisticRegression(
        solver="lbfgs", class_weight="balanced", max_iter=2000, random_state=seed
    ).fit(train_x, train["failure"])
    cal_logit = estimator.decision_function(cal_x)
    calibrator = LogisticRegression(
        C=1e6, solver="lbfgs", max_iter=2000, random_state=seed
    ).fit(np.asarray(cal_logit).reshape(-1, 1), calibration["failure"])
    return {
        "feature_fields": list(fields),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "estimator_coef": estimator.coef_[0].tolist(),
        "estimator_intercept": float(estimator.intercept_[0]),
        "calibrator_coef": float(calibrator.coef_[0, 0]),
        "calibrator_intercept": float(calibrator.intercept_[0]),
        "train_rows": len(train),
        "calibration_rows": len(calibration),
        "train_failure_rate": float(train["failure"].mean()),
        "calibration_failure_rate": float(calibration["failure"].mean()),
    }


def freeze_models(features: pd.DataFrame, outcomes: pd.DataFrame, *, seed: int = 20260825) -> dict:
    if leaked := OUTCOME_FIELDS.intersection(features.columns):
        raise ValueError(f"outcome leakage in features: {sorted(leaked)}")
    if set(features["partition"].astype(str)) - {"train", "calibration", "test"}:
        raise ValueError("feature input contains an unknown partition")
    if set(outcomes["partition"].astype(str)) - {"train", "calibration"}:
        raise ValueError("outcome input must contain TRAIN/CAL only")
    if features.duplicated(["run_id", "checkpoint"]).any() or outcomes.duplicated("run_id").any():
        raise ValueError("duplicate model input identity")
    missing = set().union(*map(set, METHOD_FEATURES.values())).difference(features.columns)
    if missing:
        raise ValueError(f"missing model fields: {sorted(missing)}")

    test_feature_rows_ignored = int((features["partition"] == "test").sum())
    fitting_features = features[features["partition"].isin({"train", "calibration"})].copy()
    joined = fitting_features.merge(
        outcomes[["run_id", "partition", "resolved"]],
        on=["run_id", "partition"], how="inner", validate="many_to_one",
    )
    if len(joined) != len(fitting_features):
        raise ValueError("not every feature row has one unsealed outcome")
    joined["failure"] = (~joined["resolved"].astype(bool)).astype(int)
    models: dict[str, dict[str, dict]] = {}
    for method, fields in METHOD_FEATURES.items():
        models[method] = {}
        for checkpoint in CHECKPOINTS:
            rows = joined[joined["checkpoint"].astype(float) == float(checkpoint)]
            train = rows[rows["partition"] == "train"]
            calibration = rows[rows["partition"] == "calibration"]
            if train["failure"].nunique() != 2 or calibration["failure"].nunique() != 2:
                raise ValueError(f"both outcome classes required for {method} at {checkpoint}")
            models[method][str(checkpoint)] = _fit_one(train, calibration, fields, seed)
    return {
        "schema_version": "rq1-frozen-model-bundle-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_TRAIN_FIT_CALIBRATION_CALIBRATED",
        "random_seed": seed,
        "failure_target": "not resolved",
        "fit_partition": "train",
        "calibration_partition": "calibration",
        "test_outcomes_read": False,
        "test_feature_rows_ignored_during_fit": test_feature_rows_ignored,
        "method_count": len(models),
        "checkpoint_count": len(CHECKPOINTS),
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--implementation-freeze", type=Path, required=True)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-out", type=Path, required=True)
    args = parser.parse_args()
    implementation = json.loads(args.implementation_freeze.read_text(encoding="utf-8"))
    if implementation.get("status") != "FROZEN_IMPLEMENTATION_READINESS":
        raise ValueError("RQ1 implementation readiness is not frozen")
    payload = freeze_models(pd.read_parquet(args.features), pd.read_parquet(args.outcomes))
    payload["implementation_commit"] = args.implementation_commit
    payload["input_hashes"] = {
        "features": _sha256(args.features),
        "outcomes": _sha256(args.outcomes),
        "implementation_freeze": _sha256(args.implementation_freeze),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.sha256_out.write_text(_sha256(args.out) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "methods": payload["method_count"]}))


if __name__ == "__main__":
    main()
