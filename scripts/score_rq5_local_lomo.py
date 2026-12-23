"""Score sealed RQ5 local features with a prospectively frozen LOMO bundle.

The scorer is fail-closed: a PRE_FREEZE candidate bundle cannot score any rows.
It produces prediction-only rows and never accepts or emits outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUTCOME_FIELDS = {"status", "resolved", "y_true", "failure"}
IDENTITY_FIELDS = {
    "run_id",
    "task_id",
    "model_family",
    "checkpoint",
    "partition",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    positive = values >= 0
    output = np.empty_like(values, dtype=float)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    negative_exp = np.exp(values[~positive])
    output[~positive] = negative_exp / (1.0 + negative_exp)
    return output


def _score_model(rows: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    fields = list(model["predictor_fields"])
    values = rows[fields].to_numpy(dtype=float)
    mean = np.asarray(model["scaler_mean"], dtype=float)
    scale = np.asarray(model["scaler_scale"], dtype=float)
    coef = np.asarray(model["estimator_coef"], dtype=float)
    if values.shape[1] != len(mean) or len(mean) != len(scale) or len(scale) != len(coef):
        raise ValueError("serialized RQ5 model dimensions are inconsistent")
    if (scale <= 0).any():
        raise ValueError("serialized RQ5 scaler contains a non-positive scale")
    raw = ((values - mean) / scale) @ coef + float(model["estimator_intercept"])
    calibrated_logit = raw * float(model["calibrator_coef"]) + float(
        model["calibrator_intercept"]
    )
    return _sigmoid(calibrated_logit)


def score_lomo_features(bundle: dict[str, Any], features: pd.DataFrame) -> pd.DataFrame:
    """Return prediction-only held-out and pooled-reference rows."""
    accepted_statuses = {
        "FROZEN_TRAIN_CAL_ONLY",
        "FROZEN_TRAIN_CAL_ONLY_EXPLORATORY",
    }
    if bundle.get("status") not in accepted_statuses:
        raise ValueError("RQ5 model bundle is not prospectively frozen")
    exploratory = bundle.get("status") == "FROZEN_TRAIN_CAL_ONLY_EXPLORATORY"
    if exploratory:
        if bundle.get("analysis_role") != "exploratory_descriptive_estimation":
            raise ValueError("RQ5 exploratory bundle has an invalid analysis role")
        if bundle.get("confirmatory_non_inferiority_claim_allowed") is not False:
            raise ValueError("RQ5 exploratory bundle cannot allow non-inferiority claims")
        if bundle.get("non_inferiority_margin") is not None:
            raise ValueError("RQ5 exploratory bundle cannot contain a non-inferiority margin")
        if bundle.get("authorized_for_one_time_exploratory_scoring") is not True:
            raise ValueError("RQ5 exploratory scoring is not authorized")
    elif bundle.get("protocol_ready_for_sealed_evaluation") is not True:
        raise ValueError("RQ5 protocol is not ready for sealed evaluation")
    if bundle.get("target_specific_retuning_allowed") is not False:
        raise ValueError("target-specific retuning must remain disabled")
    if leaked := OUTCOME_FIELDS.intersection(features.columns):
        raise ValueError(f"outcome leakage in RQ5 scoring features: {sorted(leaked)}")
    if missing := IDENTITY_FIELDS.difference(features.columns):
        raise ValueError(f"missing RQ5 scoring identity fields: {sorted(missing)}")
    if set(features["partition"].astype(str)) != {"test"}:
        raise ValueError("RQ5 sealed scorer accepts TEST features only")
    if features.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("duplicate RQ5 scoring run/checkpoint rows")

    predictor_fields = list(bundle.get("predictor_fields") or [])
    if missing := set(predictor_fields).difference(features.columns):
        raise ValueError(f"missing RQ5 scoring predictors: {sorted(missing)}")
    if not np.isfinite(features[predictor_fields].to_numpy(dtype=float)).all():
        raise ValueError("RQ5 scoring predictors must be finite and complete")

    expected_families = set(bundle.get("families") or [])
    observed_families = set(features["model_family"].astype(str))
    if observed_families != expected_families:
        raise ValueError("sealed RQ5 feature families differ from the frozen model bundle")
    expected_checkpoints = {float(value) for value in bundle.get("checkpoints") or []}
    observed_checkpoints = set(features["checkpoint"].astype(float))
    if observed_checkpoints != expected_checkpoints:
        raise ValueError("sealed RQ5 checkpoints differ from the frozen model bundle")

    outputs: list[pd.DataFrame] = []
    for target_family in sorted(expected_families):
        target_rows = features[features["model_family"].astype(str) == target_family]
        fold = bundle["folds"][target_family]
        if fold.get("target_family_seen_during_fit_or_calibration") is not False:
            raise ValueError("target-family leakage flag is not clean")
        for checkpoint in sorted(expected_checkpoints):
            rows = target_rows[target_rows["checkpoint"].astype(float) == checkpoint].copy()
            held_out_model = fold["models_by_checkpoint"][str(checkpoint)]
            pooled_model = bundle["pooled_reference_models_by_checkpoint"][str(checkpoint)]
            for mode, model in (("held_out", held_out_model), ("in_family", pooled_model)):
                scored = rows[["run_id", "task_id", "model_family", "checkpoint"]].copy()
                scored["target_model"] = target_family
                scored["access_regime"] = "local"
                scored["evaluation_mode"] = mode
                scored["risk_score"] = _score_model(rows, model)
                outputs.append(scored)
    result = pd.concat(outputs, ignore_index=True)
    if result.duplicated(["run_id", "checkpoint", "evaluation_mode"]).any():
        raise ValueError("duplicate RQ5 prediction identity")
    if not result["risk_score"].between(0.0, 1.0, inclusive="both").all():
        raise ValueError("RQ5 risk score falls outside [0, 1]")
    return result.sort_values(
        ["target_model", "run_id", "checkpoint", "evaluation_mode"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-out", type=Path, required=True)
    parser.add_argument("--select-test-partition", action="store_true")
    args = parser.parse_args()

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    features = pd.read_parquet(args.features)
    if args.select_test_partition:
        allowed = {"train", "calibration", "test"}
        if set(features["partition"].astype(str)) - allowed:
            raise ValueError("RQ5 feature input contains an unknown partition")
        features = features[features["partition"].astype(str) == "test"].copy()
    predictions = score_lomo_features(bundle, features)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(args.out, index=False)
    args.sha256_out.parent.mkdir(parents=True, exist_ok=True)
    args.sha256_out.write_text(_sha256(args.out) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "SEALED_PREDICTIONS_WRITTEN",
                "rows": len(predictions),
                "test_outcomes_read": False,
            }
        )
    )


if __name__ == "__main__":
    main()
