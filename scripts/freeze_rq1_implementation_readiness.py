"""Freeze the audited RQ1 implementation contract without running TEST inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHECKPOINTS = [0.25, 0.5, 0.75, 1.0]
DIRECT_METHODS = {
    "verbal_confidence",
    "token_likelihood_entropy",
    "self_consistency",
    "sample_disagreement",
    "trajectory_statistics",
}
LEARNED_METHODS = {"scalar_temporal_model", "tracecalib_se"}
ALL_METHODS = DIRECT_METHODS | LEARNED_METHODS


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_contract(
    readiness: dict[str, Any], *, implementation_commit: str, model_source: Path
) -> dict[str, Any]:
    methods = readiness.get("methods") or {}
    if readiness.get("status") != "READY" or set(methods) != ALL_METHODS:
        raise ValueError("RQ1 readiness must contain exactly seven READY methods")
    if any(row.get("status") != "READY" for row in methods.values()):
        raise ValueError("all RQ1 methods must be READY before contract freeze")
    if readiness.get("sealed_test_outcomes_loaded") is not False:
        raise ValueError("sealed TEST outcomes must remain unopened")
    if not implementation_commit.strip():
        raise ValueError("implementation commit is required")

    method_contracts: dict[str, Any] = {}
    for name, evidence in methods.items():
        learned = name in LEARNED_METHODS
        method_contracts[name] = {
            "status": "READY",
            "implementation_scope": (
                "fixed train-fit and calibration pipeline"
                if learned
                else "outcome-blind direct baseline feature extraction"
            ),
            "feature_contract": evidence["required_fields"],
            "fit_partition": "train",
            "calibration_partition": "calibration",
            "checkpoint_support": CHECKPOINTS,
            "hyperparameter_protocol": (
                {
                    "search": "none",
                    "preprocessing": "StandardScaler fit on TRAIN",
                    "estimator": "LogisticRegression",
                    "solver": "lbfgs",
                    "class_weight": "balanced",
                    "max_iter": 2000,
                    "random_seed": 20260825,
                    "calibrator": "logistic/Platt mapping fit on CALIBRATION",
                    "calibrator_C": 1e6,
                }
                if learned
                else {
                    "search": "none",
                    "note": (
                        "feature baseline is fixed; any learned orientation/mapping must be fit "
                        "on TRAIN and any operating-point calibration on CALIBRATION"
                    ),
                }
            ),
            "leakage_guard": {
                "outcome_fields_in_features_forbidden": True,
                "future_events_forbidden": True,
                "test_features_for_fit_or_calibration_forbidden": True,
                "test_outcomes_for_fit_calibration_or_selection_forbidden": True,
            },
        }
    return {
        "schema_version": "rq1-implementation-readiness-freeze-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "FROZEN_IMPLEMENTATION_READINESS",
        "scope": "IMPLEMENTATION_CONTRACT_ONLY_NO_EMPIRICAL_RESULTS",
        "implementation_commit": implementation_commit,
        "methods": method_contracts,
        "global_partition_contract": {
            "fit": "train",
            "calibration_and_threshold_selection": "calibration",
            "evaluation": "sealed_test_after_model_and_calibrator_lock",
            "repository_disjoint": True,
        },
        "checkpoint_support": CHECKPOINTS,
        "sealed_test_outcomes_loaded": False,
        "final_inference_run": False,
        "result_claims_generated": False,
        "publication_eligible": False,
        "inputs": {
            "readiness_status": readiness["status"],
            "accepted_feature_runs": readiness["accepted_feature_runs"],
            "accepted_checkpoint_rows": readiness["accepted_checkpoint_rows"],
            "train_outcome_runs": readiness["train_outcome_runs"],
            "calibration_outcome_runs": readiness["calibration_outcome_runs"],
            "model_source": {
                "path": model_source.as_posix(),
                "sha256": _sha256(model_source),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--model-source", type=Path, required=True)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-out", type=Path, required=True)
    args = parser.parse_args()
    readiness = json.loads(args.readiness.read_text(encoding="utf-8"))
    payload = freeze_contract(
        readiness,
        implementation_commit=args.implementation_commit,
        model_source=args.model_source,
    )
    payload["inputs"]["readiness"] = {
        "path": args.readiness.as_posix(),
        "sha256": _sha256(args.readiness),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.sha256_out.write_text(f"{_sha256(args.out)}  {args.out.as_posix()}\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "methods": len(payload["methods"])}))


if __name__ == "__main__":
    main()
