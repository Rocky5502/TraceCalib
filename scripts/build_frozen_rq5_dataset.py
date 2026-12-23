from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

OUTCOME_FIELDS = {"status", "resolved", "y_true", "risk_score"}
WHITE_BOX_PREDICTOR_FIELDS = {
    "uncertainty_mean_mean_token_entropy",
    "uncertainty_mean_mean_token_logprob",
}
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML object: {path}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def build(
    rq1_path: Path,
    outcomes_path: Path,
    models_path: Path,
    tasks_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    features = pd.read_parquet(rq1_path)
    outcomes = pd.read_parquet(outcomes_path)
    if features.empty or outcomes.empty:
        raise ValueError("RQ5 inputs must contain genuine accepted-run rows")
    if OUTCOME_FIELDS.intersection(features.columns):
        raise ValueError("Offline outcomes leaked into RQ5 black-box features")
    if features.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("Duplicate RQ5 run/checkpoint feature rows")
    if outcomes.duplicated(["run_id"]).any():
        raise ValueError("Duplicate RQ5 outcome rows")

    observed_white_box = sorted(WHITE_BOX_PREDICTOR_FIELDS.intersection(features.columns))
    features = features.drop(columns=observed_white_box)

    models = _read_yaml(models_path).get("local_models") or {}
    model_to_family = {
        str(metadata["model_id"]): str(family) for family, metadata in models.items()
    }
    model_to_revision = {
        str(metadata["model_id"]): str(metadata["revision"])
        for metadata in models.values()
    }
    observed_models = set(features["model_id"].astype(str))
    if missing := observed_models.difference(model_to_family):
        raise ValueError(f"Unknown local model IDs: {sorted(missing)}")
    for model_id in observed_models:
        revisions = set(
            features.loc[features["model_id"] == model_id, "model_revision"].astype(str)
        )
        if revisions != {model_to_revision[model_id]}:
            raise ValueError(f"Unfrozen revision for {model_id}: {sorted(revisions)}")

    task_rows = _read_json(tasks_path).get("tasks") or []
    task_metadata = {
        str(row["instance_id"]): {
            "repository": str(row["repo"]),
            "partition": str(row["partition"]),
        }
        for row in task_rows
    }
    observed_tasks = set(features["task_id"].astype(str))
    if missing := observed_tasks.difference(task_metadata):
        raise ValueError(f"Tasks absent from frozen task manifest: {sorted(missing)}")

    for frame in (features, outcomes):
        frame["model_family"] = frame["model_id"].map(model_to_family)
        frame["access_regime"] = "local"
        frame["repository"] = frame["task_id"].map(
            lambda task: task_metadata[str(task)]["repository"]
        )
        frame["partition"] = frame["task_id"].map(
            lambda task: task_metadata[str(task)]["partition"]
        )

    if "test" in set(outcomes["partition"]):
        raise ValueError("Sealed-test outcomes cannot enter progressive RQ5 pipeline validation")

    family_run_ids = {
        family: sorted(set(group["run_id"].astype(str)))
        for family, group in outcomes.groupby("model_family")
    }
    families = sorted(family_run_ids)
    folds = []
    for target in families:
        target_rows = outcomes[outcomes["model_family"] == target]
        non_target_rows = outcomes[outcomes["model_family"] != target]
        fit = sorted(
            set(
                non_target_rows.loc[
                    non_target_rows["partition"] == "train", "run_id"
                ].astype(str)
            )
        )
        calibration = sorted(
            set(
                non_target_rows.loc[
                    non_target_rows["partition"] == "calibration", "run_id"
                ].astype(str)
            )
        )
        held_out = sorted(set(target_rows["run_id"].astype(str)))
        fit_and_calibration = sorted(set(fit).union(calibration))
        overlap = sorted(
            set(fit).intersection(calibration)
            | set(fit).intersection(held_out)
            | set(calibration).intersection(held_out)
        )
        folds.append(
            {
                "target_family": target,
                "fit_families": [family for family in families if family != target],
                "fit_run_ids": fit,
                "calibration_run_ids": calibration,
                "fit_and_calibration_run_ids": fit_and_calibration,
                "pipeline_validation_held_out_run_ids": held_out,
                "partition_role_run_id_overlap": overlap,
                "target_family_present_in_fit_or_calibration": bool(
                    set(target_rows["run_id"].astype(str)).intersection(
                        fit_and_calibration
                    )
                ),
            }
        )

    predictor_fields = [
        column for column in features.columns if column not in METADATA_FIELDS
    ]
    complete_black_box_rows = not features[predictor_fields].isna().any(axis=None)
    fit_partition_present = "train" in set(outcomes["partition"])
    calibration_partition_present = "calibration" in set(outcomes["partition"])
    checks: dict[str, bool] = {
        "features_outcomes_physically_separate": True,
        "no_outcomes_in_feature_table": True,
        "exact_model_revisions": True,
        "all_three_local_families_present": len(families) == 3,
        "target_family_absent_from_every_fit_and_calibration_fold": all(
            not fold["target_family_present_in_fit_or_calibration"] for fold in folds
        ),
        "no_fit_held_out_run_overlap": all(
            not fold["partition_role_run_id_overlap"] for fold in folds
        ),
        "white_box_fields_excluded_from_common_contract": not bool(
            WHITE_BOX_PREDICTOR_FIELDS.intersection(predictor_fields)
        ),
        "black_box_common_fields_complete_for_every_row": complete_black_box_rows,
        "sealed_test_outcomes_unopened": True,
    }
    audit = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS",
        "source_kind": "genuine_accepted_frozen_runs_pipeline_validation",
        "input_run_count": int(outcomes["run_id"].nunique()),
        "feature_row_count": len(features),
        "outcome_row_count": len(outcomes),
        "families": families,
        "partitions_present": sorted(set(outcomes["partition"])),
        "black_box_common_predictor_fields": predictor_fields,
        "excluded_white_box_predictor_fields": observed_white_box,
        "offline_outcome_fields": sorted(OUTCOME_FIELDS.intersection(outcomes.columns)),
        "checks": checks,
        "production_readiness": {
            "fit_partition_present": fit_partition_present,
            "calibration_partition_present": calibration_partition_present,
            "minimum_data_requirement_frozen": False,
            "risk_model_fitted": False,
            "calibrator_fitted": False,
            "sealed_test_evaluated": False,
            "ready_for_rq5_inference": False,
        },
        "folds": folds,
        "publication_eligible": False,
        "note": (
            "Real accepted-run rows validate the RQ5 data contract only. No risk model is fit, "
            "no sealed-test outcome is opened, and no portability claim is supported."
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"RQ5 data-contract audit failed: {audit['checks']}")
    return features, outcomes, audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build outcome-separated RQ5 leave-one-family-out pipeline-validation data"
    )
    parser.add_argument("--rq1", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("artifacts/study_task_manifest.amendment02.json"),
    )
    parser.add_argument("--features-out", type=Path, required=True)
    parser.add_argument("--outcomes-out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    args = parser.parse_args()

    features, outcomes, audit = build(
        args.rq1, args.outcomes, args.models, args.tasks
    )
    for path in (args.features_out, args.outcomes_out, args.audit_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.features_out, index=False)
    outcomes.to_parquet(args.outcomes_out, index=False)
    audit["inputs"] = {
        "rq1": {"path": str(args.rq1), "sha256": _sha256(args.rq1)},
        "outcomes": {"path": str(args.outcomes), "sha256": _sha256(args.outcomes)},
        "models": {"path": str(args.models), "sha256": _sha256(args.models)},
        "tasks": {"path": str(args.tasks), "sha256": _sha256(args.tasks)},
    }
    audit["outputs"] = {
        "features": {"path": str(args.features_out), "sha256": _sha256(args.features_out)},
        "outcomes": {"path": str(args.outcomes_out), "sha256": _sha256(args.outcomes_out)},
    }
    args.audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": audit["status"],
                "input_run_count": audit["input_run_count"],
                "feature_row_count": audit["feature_row_count"],
                "families": audit["families"],
            }
        )
    )


if __name__ == "__main__":
    main()
