from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from tracecalib.analysis.contracts import (
    CHECKPOINTS,
    LOMO_METADATA_FIELDS,
    PIPELINE_VALIDATION_STATUS,
    WHITE_BOX_FIELDS,
    build_lomo_fold_contract,
    validate_online_features,
)
from tracecalib.instrumentation.schema import Stage

BASELINE_FIELDS = {
    "verbal_confidence": ("uncertainty_mean_verbal_confidence",),
    "likelihood_entropy": (
        "uncertainty_mean_mean_token_logprob",
        "uncertainty_mean_mean_token_entropy",
    ),
    "self_consistency": ("uncertainty_mean_self_consistency",),
    "sample_disagreement": ("uncertainty_mean_sample_disagreement",),
}
IDENTITY_FIELDS = {
    "run_id",
    "task_id",
    "model_id",
    "model_revision",
    "agent_id",
    "condition",
    "seed",
    "checkpoint",
    "repository",
    "partition",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _model_families(path: Path) -> dict[str, str]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML object: {path}")
    local = value.get("local_models") or {}
    return {str(meta["model_id"]): str(key) for key, meta in local.items()}


def _load_sources(
    analysis_dirs: list[Path], task_manifest_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    task_rows = _read_json(task_manifest_path).get("tasks") or []
    task_metadata = {
        str(row["instance_id"]): (str(row["repo"]), str(row["partition"]))
        for row in task_rows
    }
    rq1_frames: list[pd.DataFrame] = []
    rq2_frames: list[pd.DataFrame] = []
    outcome_frames: list[pd.DataFrame] = []
    sources: list[dict[str, object]] = []
    for directory in analysis_dirs:
        audit_path = directory / "feature_dataset_audit.json"
        rq1_path = directory / "rq1_checkpoint_features.parquet"
        rq2_path = directory / "rq2_checkpoint_stage_features.parquet"
        outcomes_path = directory / "offline_outcomes.parquet"
        audit = _read_json(audit_path)
        if audit.get("status") != "PASS" or audit.get("publication_eligible") is not False:
            raise ValueError(f"source is not accepted pipeline-validation data: {directory}")
        for name, path in (("rq1", rq1_path), ("rq2", rq2_path), ("outcomes", outcomes_path)):
            expected = str((audit.get("outputs") or {}).get(name, {}).get("sha256") or "")
            if not expected or _sha256(path) != expected:
                raise ValueError(f"source hash mismatch for {path}")
        rq1_frames.append(pd.read_parquet(rq1_path))
        rq2_frames.append(pd.read_parquet(rq2_path))
        outcome_identity = pd.read_parquet(
            outcomes_path,
            columns=[
                "run_id",
                "task_id",
                "model_id",
                "model_revision",
                "agent_id",
                "condition",
                "seed",
            ],
        )
        unsealed_run_ids = sorted(
            outcome_identity.loc[
                outcome_identity["task_id"].map(
                    lambda value: task_metadata[str(value)][1] in {"train", "calibration"}
                ),
                "run_id",
            ].astype(str)
        )
        if unsealed_run_ids:
            outcome_frames.append(
                pd.read_parquet(outcomes_path, filters=[("run_id", "in", unsealed_run_ids)])
            )
        sources.append(
            {
                "directory": str(directory),
                "valid_runs": int(audit["valid_run_count"]),
                "unsealed_outcome_runs": len(unsealed_run_ids),
                "audit_sha256": _sha256(audit_path),
            }
        )

    rq1 = pd.concat(rq1_frames, ignore_index=True)
    rq2 = pd.concat(rq2_frames, ignore_index=True)
    if not outcome_frames:
        raise ValueError("no accepted TRAIN/CALIBRATION outcomes are available")
    outcomes = pd.concat(outcome_frames, ignore_index=True)
    validate_online_features(rq1)
    if rq2.duplicated(["run_id", "checkpoint", "stage"]).any():
        raise ValueError("duplicate RQ2 run/checkpoint/stage rows across sources")
    if outcomes.duplicated("run_id").any():
        raise ValueError("duplicate outcome run IDs across sources")
    if not set(outcomes["run_id"].astype(str)).issubset(set(rq1["run_id"].astype(str))):
        raise ValueError("unsealed outcomes contain run IDs absent from RQ1 features")
    if not set(outcomes["run_id"].astype(str)).issubset(set(rq2["run_id"].astype(str))):
        raise ValueError("unsealed outcomes contain run IDs absent from RQ2 features")

    observed_tasks = set(rq1["task_id"].astype(str))
    if missing := observed_tasks.difference(task_metadata):
        raise ValueError(f"tasks absent from frozen amended manifest: {sorted(missing)}")
    for frame in (rq1, rq2, outcomes):
        frame["repository"] = frame["task_id"].map(lambda value: task_metadata[str(value)][0])
        frame["partition"] = frame["task_id"].map(lambda value: task_metadata[str(value)][1])
    return rq1, rq2, outcomes, sources


def _coverage(rq1: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (model_id, agent_id), group in rq1.groupby(["model_id", "agent_id"], sort=True):
        record: dict[str, object] = {
            "model_id": str(model_id),
            "agent_id": str(agent_id),
            "run_count": int(group["run_id"].nunique()),
            "checkpoint_row_count": len(group),
            "checkpoint_counts": {
                str(checkpoint): int((group["checkpoint"] == checkpoint).sum())
                for checkpoint in CHECKPOINTS
            },
        }
        for baseline, fields in BASELINE_FIELDS.items():
            present = all(field in group.columns for field in fields)
            complete = int(group[list(fields)].notna().all(axis=1).sum()) if present else 0
            record[baseline] = {
                "required_fields": list(fields),
                "complete_rows": complete,
                "total_rows": len(group),
                "complete": present and complete == len(group),
            }
        rows.append(record)
    return rows


def _coverage_is_complete(rows: list[dict[str, object]]) -> bool:
    for row in rows:
        for name in BASELINE_FIELDS:
            item = row[name]
            if not isinstance(item, dict) or item.get("complete") is not True:
                return False
    return True


def _rq2_contract(rq1: pd.DataFrame, rq2: pd.DataFrame) -> dict[str, object]:
    all_predictors = [column for column in rq1.columns if column not in IDENTITY_FIELDS]
    uncertainty = [column for column in all_predictors if column.startswith("uncertainty_mean_")]
    behavior = [column for column in all_predictors if column not in uncertainty]
    scalar_temporal = [
        field
        for field in (
            "checkpoint",
            "observed_progress",
            "event_count",
            "input_tokens",
            "output_tokens",
            "stage_transition_rate",
        )
        if field in rq1.columns
    ]
    train_repositories = sorted(
        set(rq2.loc[rq2["partition"] == "train", "repository"].astype(str))
    )
    calibration_repositories = sorted(
        set(rq2.loc[rq2["partition"] == "calibration", "repository"].astype(str))
    )
    test_repositories = sorted(
        set(rq2.loc[rq2["partition"] == "test", "repository"].astype(str))
    )
    transfer_folds = [
        {
            "held_out_repository": repository,
            "held_out_partition": "test",
            "fit_repositories": train_repositories,
            "calibration_repositories": calibration_repositories,
            "repository_disjoint": repository
            not in set(train_repositories).union(calibration_repositories),
            "sealed_outcomes_loaded": False,
            "fit_ready": bool(train_repositories),
            "evaluation_ready": False,
        }
        for repository in test_repositories
    ]
    return {
        "schema_version": 1,
        "status": PIPELINE_VALIDATION_STATUS,
        "task": "stage_attribution_decomposition_and_repository_transfer",
        "required_locked_target": "true_stage",
        "locked_target_available": False,
        "allowed_stages": [stage.value for stage in Stage],
        "prediction_contract": {
            "probability_fields": [f"prob_{stage.value}" for stage in Stage],
            "probabilities_sum_to_one": True,
            "evaluation_keys": ["run_id", "checkpoint", "method"],
        },
        "runner_modes": {
            "matched_scalar_temporal": scalar_temporal,
            "behavior_only": behavior,
            "stage_no_propagation": ["stage", "stage_fraction", *uncertainty],
            "tracecalib_stagewise": ["stage", "stage_fraction", *behavior, *uncertainty],
        },
        "decomposition_components": {
            name: list(fields) for name, fields in BASELINE_FIELDS.items()
        },
        "ablation_comparisons": [
            {"reference": "tracecalib_stagewise", "ablation": "behavior_only"},
            {"reference": "tracecalib_stagewise", "ablation": "stage_no_propagation"},
            {"reference": "tracecalib_stagewise", "ablation": "matched_scalar_temporal"},
        ],
        "transfer_folds": transfer_folds,
        "guards": {
            "fit_only_on_train": True,
            "threshold_and_calibration_only_on_calibration": True,
            "sealed_test_outcomes_loaded": False,
            "repository_disjoint_transfer": True,
            "future_events_forbidden": True,
        },
        "execution_ready": False,
        "blockers": [
            "locked offline failure-stage targets are not connected",
            "no accepted TRAIN-partition runs are present in this progressive snapshot",
        ],
        "publication_eligible": False,
    }


def prepare(
    analysis_dirs: list[Path], task_manifest_path: Path, models_path: Path
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    rq1, rq2, outcomes, sources = _load_sources(analysis_dirs, task_manifest_path)
    model_to_family = _model_families(models_path)
    if missing := set(rq1["model_id"].astype(str)).difference(model_to_family):
        raise ValueError(f"models absent from frozen configuration: {sorted(missing)}")

    coverage = _coverage(rq1)
    baseline_audit: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": PIPELINE_VALIDATION_STATUS,
        "source_kind": "genuine_accepted_frozen_runs",
        "accepted_run_count": int(rq1["run_id"].nunique()),
        "unsealed_outcome_run_count": int(outcomes["run_id"].nunique()),
        "rq1_checkpoint_rows": len(rq1),
        "rq2_checkpoint_stage_rows": len(rq2),
        "checkpoints": list(CHECKPOINTS),
        "model_agent_coverage": coverage,
        "all_model_agent_baselines_complete": _coverage_is_complete(coverage),
        "features_outcomes_physically_separate": True,
        "future_event_leakage_guard": "PASS",
        "sources": sources,
        "publication_eligible": False,
        "note": "Coverage and runner-contract validation only; no inferential claim is supported.",
    }
    rq2_contract = _rq2_contract(rq1, rq2)

    unsealed_ids = set(outcomes["run_id"].astype(str))
    rq5_features = rq1[rq1["run_id"].astype(str).isin(unsealed_ids)].copy()
    rq5_outcomes = outcomes[outcomes["run_id"].astype(str).isin(unsealed_ids)].copy()
    rq5_features["model_family"] = rq5_features["model_id"].map(model_to_family)
    rq5_outcomes["model_family"] = rq5_outcomes["model_id"].map(model_to_family)
    rq5_features["access_regime"] = "local"
    rq5_outcomes["access_regime"] = "local"
    rq5_features = rq5_features.drop(
        columns=list(WHITE_BOX_FIELDS.intersection(rq5_features.columns))
    )
    validate_online_features(rq5_features)
    if "test" in set(rq5_outcomes["partition"].astype(str)):
        raise ValueError("sealed-test outcome entered RQ5 unsealed output")
    predictor_fields = [
        field for field in rq5_features.columns if field not in LOMO_METADATA_FIELDS
    ]
    families = sorted(set(rq5_outcomes["model_family"].astype(str)))
    folds = [build_lomo_fold_contract(rq5_outcomes, target_family=family) for family in families]
    rq5_contract: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": PIPELINE_VALIDATION_STATUS,
        "contract_id": "common_black_box_stagewise_v1",
        "input_partitions": sorted(set(rq5_outcomes["partition"].astype(str))),
        "sealed_test_outcomes_loaded": False,
        "unsealed_run_count": int(rq5_outcomes["run_id"].nunique()),
        "feature_row_count": len(rq5_features),
        "predictor_fields": predictor_fields,
        "white_box_fields_excluded": sorted(WHITE_BOX_FIELDS),
        "folds": folds,
        "ablation_contracts": {
            "endpoint_confidence": ["checkpoint", "uncertainty_mean_verbal_confidence"],
            "within_model_self_consistency": ["uncertainty_mean_self_consistency"],
            "common_black_box_stagewise": predictor_fields,
            "cross_model_disagreement": [],
            "white_box_extension": sorted(WHITE_BOX_FIELDS),
        },
        "guards": {
            "target_family_fit_forbidden": True,
            "target_family_calibration_forbidden": True,
            "target_specific_feature_selection_forbidden": True,
            "target_specific_threshold_tuning_forbidden": True,
            "sealed_test_outcome_loading_forbidden": True,
        },
        "fit_ready": all(bool(fold["fit_ready"]) for fold in folds),
        "calibration_ready": all(bool(fold["calibration_ready"]) for fold in folds),
        "evaluation_ready": False,
        "publication_eligible": False,
        "blockers": [
            "no accepted TRAIN-partition runs are present in this progressive snapshot",
            "sealed-test evaluation remains intentionally locked",
            "cross-model disagreement inputs are not yet constructed",
        ],
        "note": (
            "TRAIN/CALIBRATION preparation only; no model is fit and no target outcome "
            "is evaluated."
        ),
    }
    return rq1, rq2, outcomes, baseline_audit, rq2_contract, rq5_contract | {
        "_rq5_features": rq5_features,
        "_rq5_outcomes": rq5_outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-safe progressive RQ1/RQ2/RQ5 inputs"
    )
    parser.add_argument("--analysis-dir", type=Path, action="append", required=True)
    parser.add_argument(
        "--task-manifest",
        type=Path,
        default=Path("artifacts/study_task_manifest.amendment02.json"),
    )
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rq1, rq2, outcomes, audit, rq2_contract, rq5_payload = prepare(
        args.analysis_dir, args.task_manifest, args.models
    )
    rq5_features = rq5_payload.pop("_rq5_features")
    rq5_outcomes = rq5_payload.pop("_rq5_outcomes")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "rq1_features": args.output_dir / "rq1_checkpoint_features.parquet",
        "rq2_features": args.output_dir / "rq2_checkpoint_stage_features.parquet",
        "unsealed_outcomes": args.output_dir / "unsealed_train_calibration_outcomes.parquet",
        "rq5_features": args.output_dir / "rq5_black_box_features_unsealed.parquet",
        "rq5_outcomes": args.output_dir / "rq5_outcomes_unsealed.parquet",
        "baseline_audit": args.output_dir / "baseline_feature_availability.json",
        "rq2_contract": args.output_dir / "rq2_runner_contract.json",
        "rq5_contract": args.output_dir / "rq5_lomo_runner_contract.json",
    }
    rq1.to_parquet(outputs["rq1_features"], index=False)
    rq2.to_parquet(outputs["rq2_features"], index=False)
    outcomes[outcomes["partition"].isin({"train", "calibration"})].to_parquet(
        outputs["unsealed_outcomes"], index=False
    )
    rq5_features.to_parquet(outputs["rq5_features"], index=False)
    rq5_outcomes.to_parquet(outputs["rq5_outcomes"], index=False)
    for key, payload in (
        ("baseline_audit", audit),
        ("rq2_contract", rq2_contract),
        ("rq5_contract", rq5_payload),
    ):
        outputs[key].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": PIPELINE_VALIDATION_STATUS,
        "publication_eligible": False,
        "outputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in outputs.items()
        },
        "no_model_fitted": True,
        "no_inferential_claims_generated": True,
        "sealed_test_outcomes_loaded": False,
    }
    manifest_path = args.output_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "accepted_runs": audit["accepted_run_count"]}))


if __name__ == "__main__":
    main()
