from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tracecalib.analysis.contracts import CHECKPOINTS, OUTCOME_FIELDS
from tracecalib.features import extract_prefix_features, read_trace
from tracecalib.instrumentation.schema import Stage
from tracecalib.reporting.full_study import VALID_STATUSES

PIPELINE_STATUS = "PIPELINE_VALIDATION_ONLY"
BASELINE_FIELDS = {
    "verbal_confidence": ("uncertainty_mean_verbal_confidence",),
    "token_likelihood_entropy": (
        "uncertainty_mean_mean_token_logprob",
        "uncertainty_mean_mean_token_entropy",
    ),
    "self_consistency": ("uncertainty_mean_self_consistency",),
    "sample_disagreement": ("uncertainty_mean_sample_disagreement",),
    "trajectory_statistics": (
        "event_count",
        "unique_stage_count",
        "stage_transition_rate",
        "input_tokens",
        "output_tokens",
        "tool_error_fraction",
        "action_repeat_rate",
    ),
}
IDENTITY_FIELDS = {
    "run_id",
    "task_id",
    "model_id",
    "model_revision",
    "agent_id",
    "condition",
    "seed",
    "repository",
    "partition",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def accepted_run_ids(
    audit_paths: list[Path],
    *,
    accounting_path: Path,
    carry_forward_ledger: Path,
    plan_path: Path,
    replacement_manifest_path: Path,
) -> tuple[list[str], dict[str, Any]]:
    """Resolve the governed accepted set without inspecting any resolution outcome."""
    accepted: set[str] = set()
    sources: list[dict[str, object]] = []
    for path in audit_paths:
        audit = _load_json(path)
        cells = audit.get("eligible_cells")
        if cells is None:
            cells = audit.get("cells") or []
        ids = {
            str(cell["run_id"])
            for cell in cells
            if cell.get("passed") is True and cell.get("valid") is True
        }
        if not ids:
            raise ValueError(f"acceptance audit has no accepted-valid cells: {path}")
        accepted.update(ids)
        sources.append({"path": str(path), "sha256": _sha256(path), "accepted": len(ids)})

    plan_ids = {str(cell["run_id"]) for cell in (_load_json(plan_path).get("cells") or [])}
    replacements = _load_json(replacement_manifest_path).get("relationships") or []
    governed_originals = {str(item["original_run_id"]) for item in replacements}
    # Earlier tranche audits are immutable historical evidence and can contain an original
    # execution that a later frozen replacement amendment removed from the estimand. Apply the
    # current governance before adding the audited set to analysis; never treat both an original
    # and its replacement as observations.
    superseded_audit_ids = sorted(governed_originals.intersection(accepted))
    accepted.difference_update(governed_originals)
    ledger = pd.read_csv(
        carry_forward_ledger,
        usecols=["run_id", "valid", "status", "record_sha256", "evaluation_sha256"],
    )
    carry_candidates = ledger[
        ledger["valid"].eq(True)
        & ledger["status"].isin(VALID_STATUSES)
        & ledger["run_id"].astype(str).str.startswith("study-")
        & ledger["run_id"].astype(str).isin(plan_ids)
        & ~ledger["run_id"].astype(str).isin(governed_originals)
        & ~ledger["run_id"].astype(str).isin(accepted)
    ]
    carry_ids = sorted(set(carry_candidates["run_id"].astype(str)))
    accepted.update(carry_ids)

    accounting = _load_json(accounting_path)
    expected = int(accounting["accepted_valid_observations"])
    if len(accepted) != expected:
        raise ValueError(
            f"expected {expected} governed accepted-valid runs, observed {len(accepted)}"
        )
    if governed_originals.intersection(accepted):
        raise ValueError("governed replaced original entered accepted analysis set")
    evidence = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "FROZEN_ACCEPTED_INPUT_SET",
        "accepted_valid_run_count": len(accepted),
        "acceptance_audits": sources,
        "carry_forward_run_ids": carry_ids,
        "carry_forward_ledger": {
            "path": str(carry_forward_ledger),
            "sha256": _sha256(carry_forward_ledger),
        },
        "cumulative_accounting": {
            "path": str(accounting_path),
            "sha256": _sha256(accounting_path),
            "expected_accepted_valid": expected,
        },
        "governed_replaced_originals_excluded": len(governed_originals),
        "superseded_historical_audit_run_ids_excluded": superseded_audit_ids,
        "governed_technical_exclusions_are_outcomes": False,
        "pipeline_only_unaccepted_cells_included": False,
        "infrastructure_failures_included": False,
        "run_ids": sorted(accepted),
    }
    return sorted(accepted), evidence


def _task_metadata(path: Path) -> dict[str, dict[str, str]]:
    return {
        str(row["instance_id"]): {
            "repository": str(row["repo"]),
            "partition": str(row["partition"]),
        }
        for row in (_load_json(path).get("tasks") or [])
    }


def build_features(
    run_ids: list[str], runs_root: Path, task_manifest_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tasks = _task_metadata(task_manifest_path)
    prefixes: list[dict[str, Any]] = []
    unsealed_outcomes: list[dict[str, Any]] = []
    for run_id in run_ids:
        run_dir = runs_root / run_id
        record = _load_json(run_dir / "run_record.json")
        status = str(record.get("status") or "")
        if status not in VALID_STATUSES:
            raise ValueError(f"accepted run has non-valid record status: {run_id}: {status}")
        task_id = str(record["task_id"])
        if task_id not in tasks:
            raise ValueError(f"accepted task absent from frozen manifest: {task_id}")
        metadata = tasks[task_id]
        identity = {
            "run_id": run_id,
            "task_id": task_id,
            "model_id": str(record["model_id"]),
            "model_revision": str(record["model_revision"]),
            "agent_id": str(record["agent_id"]),
            "condition": str(record["condition"]),
            "seed": int(record["seed"]),
            "repository": metadata["repository"],
            "partition": metadata["partition"],
        }
        events = read_trace(run_dir / "normalized_trace.jsonl")
        if not events:
            raise ValueError(f"accepted run has empty trace: {run_id}")
        for checkpoint in CHECKPOINTS:
            prefixes.append(identity | extract_prefix_features(events, checkpoint))

        # Test outcomes stay sealed: evaluation files are opened only for train/calibration rows.
        if metadata["partition"] in {"train", "calibration"}:
            evaluation = _load_json(run_dir / "evaluation" / "summary.json")
            unsealed_outcomes.append(
                identity | {"status": status, "resolved": bool(evaluation.get("resolved"))}
            )

    rq1 = pd.DataFrame(prefixes)
    outcomes = pd.DataFrame(unsealed_outcomes)
    if rq1.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("duplicate RQ1 run/checkpoint rows")
    if len(rq1) != len(run_ids) * len(CHECKPOINTS):
        raise ValueError("incomplete RQ1 checkpoint grid")
    if leaked := OUTCOME_FIELDS.intersection(rq1.columns):
        raise ValueError(f"offline outcome leaked into RQ1 features: {sorted(leaked)}")
    if outcomes.duplicated("run_id").any():
        raise ValueError("duplicate unsealed outcome rows")
    if "test" in set(outcomes["partition"].astype(str)):
        raise ValueError("sealed-test outcome entered unsealed outcome table")

    feature_columns = [column for column in rq1.columns if column not in IDENTITY_FIELDS]
    shared = [column for column in feature_columns if not column.startswith("stage_fraction_")]
    stage_rows: list[dict[str, Any]] = []
    for row in rq1.to_dict(orient="records"):
        identity = {column: row[column] for column in IDENTITY_FIELDS}
        context = {column: row[column] for column in shared}
        for stage in Stage:
            stage_rows.append(
                identity
                | context
                | {"stage": stage.value, "stage_fraction": row[f"stage_fraction_{stage.value}"]}
            )
    rq2 = pd.DataFrame(stage_rows)
    if rq2.duplicated(["run_id", "checkpoint", "stage"]).any():
        raise ValueError("duplicate RQ2 run/checkpoint/stage rows")
    if len(rq2) != len(rq1) * len(Stage):
        raise ValueError("incomplete RQ2 stage-long grid")
    return rq1, rq2, outcomes


def _missing(frame: pd.DataFrame, fields: tuple[str, ...]) -> int:
    if not set(fields).issubset(frame.columns):
        return len(frame) * len(set(fields).difference(frame.columns))
    return int(frame[list(fields)].isna().sum().sum())


def rq1_audit(rq1: pd.DataFrame, outcomes: pd.DataFrame) -> dict[str, Any]:
    predictors = [column for column in rq1.columns if column not in IDENTITY_FIELDS]
    methods: dict[str, dict[str, str]] = {}
    for method, fields in BASELINE_FIELDS.items():
        missing = _missing(rq1, fields)
        methods[method] = {
            "status": "READY" if missing == 0 else "PARTIAL",
            "reason": (
                "all required checkpoint features are complete"
                if missing == 0
                else f"{missing} required feature values are missing"
            ),
        }
    methods["scalar_temporal_model"] = {
        "status": "PARTIAL",
        "reason": (
            "predictors are complete; prespecified fitting/calibration runner is not finalized"
        ),
    }
    methods["tracecalib_se"] = {
        "status": "PARTIAL",
        "reason": (
            "stage-wise predictors are complete; production fitting pipeline is not finalized"
        ),
    }
    partition = rq1[["run_id", "task_id", "partition"]].drop_duplicates()
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": PIPELINE_STATUS,
        "accepted_runs_represented": int(rq1["run_id"].nunique()),
        "checkpoint_rows": len(rq1),
        "checkpoints": list(CHECKPOINTS),
        "partition_coverage": {
            name: {
                "runs": int(group["run_id"].nunique()),
                "tasks": int(group["task_id"].nunique()),
            }
            for name, group in partition.groupby("partition", sort=True)
        },
        "missing_feature_values": int(rq1[predictors].isna().sum().sum()),
        "rows_with_missing_features": int(rq1[predictors].isna().any(axis=1).sum()),
        "duplicate_run_checkpoint_rows": int(rq1.duplicated(["run_id", "checkpoint"]).sum()),
        "leakage_check": {
            "result": "PASS",
            "outcome_fields_in_features": sorted(OUTCOME_FIELDS.intersection(rq1.columns)),
            "sealed_test_outcomes_loaded": False,
            "features_outcomes_physically_separate": True,
            "unsealed_outcome_runs": int(outcomes["run_id"].nunique()),
        },
        "method_readiness": methods,
        "publication_eligible": False,
        "inferential_analysis_run": False,
    }


def rq2_audit(rq2: pd.DataFrame) -> dict[str, Any]:
    measures = [
        "stage_fraction",
        *[field for fields in BASELINE_FIELDS.values() for field in fields],
    ]
    methods = {
        "stage_attribution_model": {
            "status": "BLOCKED",
            "reason": "locked offline true-stage targets are not connected",
        },
        "scalar_risk_comparator": {
            "status": "PARTIAL",
            "reason": "predictors and contract exist; fitted predictions are absent",
        },
        "no_propagation_comparator": {
            "status": "PARTIAL",
            "reason": "stage-long inputs and contract exist; fitted predictions are absent",
        },
        "top_1": {
            "status": "PARTIAL",
            "reason": "evaluator exists; locked targets and prediction probabilities are absent",
        },
        "top_2": {
            "status": "PARTIAL",
            "reason": "evaluator exists; locked targets and prediction probabilities are absent",
        },
        "macro_f1": {
            "status": "PARTIAL",
            "reason": "evaluator exists; locked targets and predictions are absent",
        },
        "stage_calibration": {
            "status": "PARTIAL",
            "reason": "ECE evaluator exists; calibrated stage probabilities are absent",
        },
        "decomposition_ablations": {
            "status": "PARTIAL",
            "reason": "feature groups and comparisons are specified; models are not fitted",
        },
        "cross_model_transfer": {
            "status": "PARTIAL",
            "reason": "all model families are covered; locked targets and predictions are absent",
        },
        "cross_agent_transfer": {
            "status": "PARTIAL",
            "reason": "both agents are covered; locked targets and predictions are absent",
        },
        "cross_repository_transfer": {
            "status": "PARTIAL",
            "reason": (
                "repository-disjoint partitions exist; locked targets and predictions are absent"
            ),
        },
    }
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": PIPELINE_STATUS,
        "runs_represented": int(rq2["run_id"].nunique()),
        "checkpoint_stage_rows": len(rq2),
        "rows_per_stage": {
            str(key): int(value) for key, value in rq2.groupby("stage").size().items()
        },
        "rows_per_model": {
            str(key): int(value) for key, value in rq2.groupby("model_id").size().items()
        },
        "rows_per_agent": {
            str(key): int(value) for key, value in rq2.groupby("agent_id").size().items()
        },
        "rows_per_condition": {
            str(key): int(value) for key, value in rq2.groupby("condition").size().items()
        },
        "partition_coverage": {
            str(key): {
                "runs": int(group["run_id"].nunique()),
                "tasks": int(group["task_id"].nunique()),
                "rows": len(group),
            }
            for key, group in rq2.groupby("partition", sort=True)
        },
        "missing_stage_measurements": _missing(rq2, tuple(dict.fromkeys(measures))),
        "duplicate_run_checkpoint_stage_rows": int(
            rq2.duplicated(["run_id", "checkpoint", "stage"]).sum()
        ),
        "leakage_check": {
            "result": "PASS",
            "outcome_fields_in_features": sorted(OUTCOME_FIELDS.intersection(rq2.columns)),
            "sealed_test_outcomes_loaded": False,
        },
        "method_readiness": methods,
        "publication_eligible": False,
        "inferential_analysis_run": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh outcome-locked RQ1/RQ2 accepted data")
    parser.add_argument("--acceptance-audit", type=Path, action="append", required=True)
    parser.add_argument("--accounting", type=Path, required=True)
    parser.add_argument("--carry-forward-ledger", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--replacement-manifest", type=Path, required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    run_ids, accepted_manifest = accepted_run_ids(
        args.acceptance_audit,
        accounting_path=args.accounting,
        carry_forward_ledger=args.carry_forward_ledger,
        plan_path=args.plan,
        replacement_manifest_path=args.replacement_manifest,
    )
    rq1, rq2, outcomes = build_features(run_ids, args.runs_root, args.task_manifest)
    rq1_report = rq1_audit(rq1, outcomes)
    rq2_report = rq2_audit(rq2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "accepted_run_manifest": args.output_dir / "accepted_run_manifest.json",
        "rq1_features": args.output_dir / "rq1_checkpoint_features.parquet",
        "rq1_audit": args.output_dir / "rq1_readiness_audit.json",
        "rq2_features": args.output_dir / "rq2_stage_long_features.parquet",
        "rq2_audit": args.output_dir / "rq2_readiness_audit.json",
        "unsealed_outcomes": args.output_dir / "unsealed_train_calibration_outcomes.parquet",
    }
    outputs["accepted_run_manifest"].write_text(
        json.dumps(accepted_manifest, indent=2) + "\n", encoding="utf-8"
    )
    rq1.to_parquet(outputs["rq1_features"], index=False)
    outputs["rq1_audit"].write_text(json.dumps(rq1_report, indent=2) + "\n", encoding="utf-8")
    rq2.to_parquet(outputs["rq2_features"], index=False)
    outputs["rq2_audit"].write_text(json.dumps(rq2_report, indent=2) + "\n", encoding="utf-8")
    outcomes.to_parquet(outputs["unsealed_outcomes"], index=False)
    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": PIPELINE_STATUS,
        "accepted_valid_runs": len(run_ids),
        "sealed_test_outcomes_loaded": False,
        "no_inference_run": True,
        "publication_eligible": False,
        "outputs": {
            name: {"path": str(path), "sha256": _sha256(path)} for name, path in outputs.items()
        },
    }
    (args.output_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": PIPELINE_STATUS,
                "accepted_runs": len(run_ids),
                "rq1_rows": len(rq1),
                "rq2_rows": len(rq2),
            }
        )
    )


if __name__ == "__main__":
    main()
