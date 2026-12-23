"""Prepare deterministic RQ5 local leave-one-model-family-out model candidates.

This script is deliberately TRAIN/CAL-only.  It serializes fitted coefficients and
calibration mappings so the sealed target-family evaluation can later be executed
without target-specific retuning.  The resulting bundle remains a candidate while
the RQ5 protocol is PRE_FREEZE; it is not a publication result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

METADATA_FIELDS = {
    "run_id",
    "task_id",
    "model_id",
    "model_revision",
    "model_family",
    "agent_id",
    "condition",
    "seed",
    "checkpoint",
    "access_regime",
    "repository",
    "partition",
}
OUTCOME_FIELDS = {"status", "resolved", "y_true", "risk_score", "failure"}
ALLOWED_OUTCOME_PARTITIONS = {"train", "calibration"}
ALLOWED_FEATURE_PARTITIONS = {*ALLOWED_OUTCOME_PARTITIONS, "test"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML object: {path}")
    return value


def _fit_one(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    predictor_fields: list[str],
    *,
    seed: int,
) -> dict[str, Any]:
    y_train = train["failure"].astype(int)
    y_calibration = calibration["failure"].astype(int)
    if y_train.nunique() != 2 or y_calibration.nunique() != 2:
        raise ValueError("TRAIN and CALIBRATION must each contain both failure classes")

    scaler = StandardScaler().fit(train[predictor_fields])
    train_x = scaler.transform(train[predictor_fields])
    calibration_x = scaler.transform(calibration[predictor_fields])
    estimator = LogisticRegression(
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    ).fit(train_x, y_train)
    calibration_logits = estimator.decision_function(calibration_x)
    calibrator = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    ).fit(np.asarray(calibration_logits).reshape(-1, 1), y_calibration)
    return {
        "predictor_fields": predictor_fields,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "estimator_coef": estimator.coef_[0].tolist(),
        "estimator_intercept": float(estimator.intercept_[0]),
        "calibrator_coef": float(calibrator.coef_[0, 0]),
        "calibrator_intercept": float(calibrator.intercept_[0]),
        "train_rows": int(len(train)),
        "calibration_rows": int(len(calibration)),
        "train_failure_rate": float(y_train.mean()),
        "calibration_failure_rate": float(y_calibration.mean()),
    }


def prepare_candidate_bundle(
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    audit: dict[str, Any],
    protocol: dict[str, Any],
    *,
    seed: int = 20260825,
) -> dict[str, Any]:
    """Fit pooled and LOMO candidates without reading sealed TEST outcomes."""
    if audit.get("status") != "PASS":
        raise ValueError("RQ5 input audit must pass")
    if leaked := OUTCOME_FIELDS.intersection(features.columns):
        raise ValueError(f"outcome leakage in RQ5 features: {sorted(leaked)}")
    if features.empty or outcomes.empty:
        raise ValueError("RQ5 candidate fitting inputs cannot be empty")
    if features.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("duplicate RQ5 run/checkpoint feature rows")
    if outcomes.duplicated("run_id").any():
        raise ValueError("duplicate RQ5 outcome run IDs")
    if set(features["partition"].astype(str)) - ALLOWED_FEATURE_PARTITIONS:
        raise ValueError("feature input contains an unknown partition")
    if set(outcomes["partition"].astype(str)) - ALLOWED_OUTCOME_PARTITIONS:
        raise ValueError("outcome input contains sealed TEST or unknown partitions")

    predictor_fields = list(audit.get("black_box_common_predictor_fields") or [])
    if not predictor_fields:
        raise ValueError("RQ5 audit contains no common black-box predictors")
    if missing := set(predictor_fields).difference(features.columns):
        raise ValueError(f"missing RQ5 predictors: {sorted(missing)}")
    values = features[predictor_fields].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("RQ5 predictors must be finite and complete")

    test_feature_rows_ignored = int((features["partition"].astype(str) == "test").sum())
    fitting_features = features[
        features["partition"].astype(str).isin(ALLOWED_OUTCOME_PARTITIONS)
    ].copy()
    joined = fitting_features.merge(
        outcomes[["run_id", "partition", "model_family", "resolved"]],
        on=["run_id", "partition", "model_family"],
        how="inner",
        validate="many_to_one",
    )
    if len(joined) != len(fitting_features):
        raise ValueError("every RQ5 feature row must match exactly one unsealed outcome")
    joined["failure"] = (~joined["resolved"].astype(bool)).astype(int)

    expected_families = sorted(audit.get("families") or [])
    observed_families = sorted(joined["model_family"].astype(str).unique())
    if observed_families != expected_families or len(observed_families) < 3:
        raise ValueError("RQ5 families do not match the passed data-contract audit")

    observed_checkpoints = sorted(float(value) for value in joined["checkpoint"].unique())
    folds: dict[str, Any] = {}
    for target_family in observed_families:
        fit_families = [family for family in observed_families if family != target_family]
        fold_rows = joined[joined["model_family"].isin(fit_families)].copy()
        if target_family in set(fold_rows["model_family"].astype(str)):
            raise AssertionError("target family entered its own LOMO fit/calibration rows")
        checkpoint_models: dict[str, Any] = {}
        for checkpoint in observed_checkpoints:
            rows = fold_rows[fold_rows["checkpoint"].astype(float) == checkpoint]
            train = rows[rows["partition"] == "train"]
            calibration = rows[rows["partition"] == "calibration"]
            checkpoint_models[str(checkpoint)] = _fit_one(
                train, calibration, predictor_fields, seed=seed
            )
        folds[target_family] = {
            "target_family": target_family,
            "fit_families": fit_families,
            "target_family_seen_during_fit_or_calibration": False,
            "models_by_checkpoint": checkpoint_models,
        }

    pooled_models: dict[str, Any] = {}
    for checkpoint in observed_checkpoints:
        rows = joined[joined["checkpoint"].astype(float) == checkpoint]
        pooled_models[str(checkpoint)] = _fit_one(
            rows[rows["partition"] == "train"],
            rows[rows["partition"] == "calibration"],
            predictor_fields,
            seed=seed,
        )

    protocol_status = str(protocol.get("status", "UNKNOWN"))
    margin = (
        (protocol.get("statistics") or {}).get("non_inferiority_margin")
        if isinstance(protocol.get("statistics"), dict)
        else None
    )
    unresolved_margin_values = {None, "TO_FREEZE_BEFORE_SEALED_TEST"}
    protocol_ready = protocol_status == "FROZEN" and margin not in unresolved_margin_values
    return {
        "schema_version": "rq5-local-lomo-candidate-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PREPARED_TRAIN_CAL_ONLY",
        "publication_eligible": False,
        "protocol_status_observed": protocol_status,
        "non_inferiority_margin_observed": margin,
        "protocol_ready_for_sealed_evaluation": protocol_ready,
        "random_seed": seed,
        "failure_target": "not resolved",
        "fit_partition": "train",
        "calibration_partition": "calibration",
        "test_outcomes_read": False,
        "test_feature_rows_ignored_during_fit": test_feature_rows_ignored,
        "target_specific_retuning_allowed": False,
        "families": observed_families,
        "checkpoints": observed_checkpoints,
        "predictor_fields": predictor_fields,
        "folds": folds,
        "pooled_reference_models_by_checkpoint": pooled_models,
        "checks": {
            "data_contract_audit_passed": True,
            "train_cal_only": True,
            "target_family_absent_from_lomo_fit_and_calibration": True,
            "all_predictors_finite": True,
            "sealed_test_outcomes_unopened": True,
            "target_specific_retuning_disabled": True,
        },
        "note": (
            "Candidate coefficients validate the complete TRAIN/CAL LOMO fitting path. "
            "They are not RQ5 results and cannot be used for sealed evaluation or publication "
            "until the RQ5 protocol and non-inferiority margin are prospectively frozen."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/experiments/rq5.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260825)
    args = parser.parse_args()

    bundle = prepare_candidate_bundle(
        pd.read_parquet(args.features),
        pd.read_parquet(args.outcomes),
        _read_json(args.audit),
        _read_yaml(args.protocol),
        seed=args.seed,
    )
    bundle["input_hashes"] = {
        "features": _sha256(args.features),
        "outcomes": _sha256(args.outcomes),
        "audit": _sha256(args.audit),
        "protocol": _sha256(args.protocol),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    args.sha256_out.parent.mkdir(parents=True, exist_ok=True)
    args.sha256_out.write_text(_sha256(args.out) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": bundle["status"],
                "families": bundle["families"],
                "checkpoints": bundle["checkpoints"],
                "publication_eligible": bundle["publication_eligible"],
            }
        )
    )


if __name__ == "__main__":
    main()
