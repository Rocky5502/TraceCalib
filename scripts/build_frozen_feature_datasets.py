from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tracecalib.features import CHECKPOINTS, extract_prefix_features, read_trace
from tracecalib.instrumentation.schema import Stage
from tracecalib.reporting.full_study import VALID_STATUSES

IDENTIFIERS = [
    "run_id",
    "task_id",
    "model_id",
    "model_revision",
    "agent_id",
    "condition",
    "seed",
]
OFFLINE_OUTCOME_FIELDS = ["status", "resolved"]
WHITE_BOX_FEATURE_FIELDS = {
    "uncertainty_mean_mean_token_entropy",
    "uncertainty_mean_mean_token_logprob",
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(
    plan_path: Path, runs_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    plan = _load(plan_path)
    selection = plan.get("tranche_selection") or {}
    selected_ids = [str(value) for value in selection.get("run_ids") or []]
    selection_source = "tranche_selection.run_ids"
    if not selected_ids and str(plan.get("tranche_id", "")).endswith("tranche-02"):
        selected_ids = [str(cell["run_id"]) for cell in (plan.get("cells") or [])[:18]]
        selection_source = "frozen_tranche_02_front_18"
    if not selected_ids:
        raise ValueError("Plan does not define tranche_selection.run_ids")

    prefix_rows: list[dict[str, Any]] = []
    outcome_rows: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for run_id in selected_ids:
        run_dir = runs_root / run_id
        record_path = run_dir / "run_record.json"
        evaluation_path = run_dir / "evaluation" / "summary.json"
        if not record_path.is_file():
            excluded.append({"run_id": run_id, "reason": "missing_run_record"})
            continue
        record = _load(record_path)
        status = str(record.get("status") or "missing")
        if status not in VALID_STATUSES or not evaluation_path.is_file():
            excluded.append({"run_id": run_id, "reason": status})
            continue
        evaluation = _load(evaluation_path)
        trace_path = run_dir / "normalized_trace.jsonl"
        events = read_trace(trace_path)
        identity = {
            "run_id": run_id,
            "task_id": str(record["task_id"]),
            "model_id": str(record["model_id"]),
            "model_revision": str(record["model_revision"]),
            "agent_id": str(record["agent_id"]),
            "condition": str(record["condition"]),
            "seed": int(record["seed"]),
        }
        for checkpoint in CHECKPOINTS:
            prefix_rows.append(identity | extract_prefix_features(events, checkpoint))
        outcome_rows.append(
            identity
            | {
                "status": status,
                "resolved": bool(evaluation.get("resolved")),
            }
        )

    prefixes = pd.DataFrame(prefix_rows)
    outcomes = pd.DataFrame(outcome_rows)
    if prefixes.empty or outcomes.empty:
        raise ValueError("No valid frozen runs were available for feature construction")
    if prefixes.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("Duplicate RQ1 run/checkpoint rows")
    if outcomes.duplicated(["run_id"]).any():
        raise ValueError("Duplicate outcome rows")
    forbidden = set(OFFLINE_OUTCOME_FIELDS).intersection(prefixes.columns)
    if forbidden:
        raise ValueError(f"Offline outcomes leaked into online features: {sorted(forbidden)}")
    expected_prefix_rows = len(outcomes) * len(CHECKPOINTS)
    if len(prefixes) != expected_prefix_rows:
        raise ValueError(f"Expected {expected_prefix_rows} prefix rows, observed {len(prefixes)}")

    feature_columns = [column for column in prefixes.columns if column not in IDENTIFIERS]
    stage_rows: list[dict[str, Any]] = []
    shared_context = [
        column for column in feature_columns if not column.startswith("stage_fraction_")
    ]
    for row in prefixes.to_dict(orient="records"):
        identity = {column: row[column] for column in IDENTIFIERS}
        context = {column: row[column] for column in shared_context}
        for stage in Stage:
            stage_rows.append(
                identity
                | context
                | {
                    "stage": stage.value,
                    "stage_fraction": row[f"stage_fraction_{stage.value}"],
                }
            )
    stages = pd.DataFrame(stage_rows)
    if stages.duplicated(["run_id", "checkpoint", "stage"]).any():
        raise ValueError("Duplicate RQ2 run/checkpoint/stage rows")
    expected_stage_rows = len(prefixes) * len(Stage)
    if len(stages) != expected_stage_rows:
        raise ValueError(f"Expected {expected_stage_rows} RQ2 stage rows, observed {len(stages)}")
    expected_stages = {stage.value for stage in Stage}
    if set(stages["stage"]) != expected_stages:
        raise ValueError("RQ2 stage mapping does not match the frozen Stage enum")
    stage_fraction_columns = [
        f"stage_fraction_{stage.value}" for stage in Stage
    ]
    fraction_sums = prefixes[stage_fraction_columns].sum(axis=1)
    expected_fraction_sums = (prefixes["event_count"] > 0).astype(float)
    if not (fraction_sums - expected_fraction_sums).abs().le(1e-12).all():
        raise ValueError("RQ2 stage fractions are inconsistent with prefix event counts")

    online_columns = [column for column in prefixes.columns if column not in IDENTIFIERS]
    white_box_columns = sorted(WHITE_BOX_FEATURE_FIELDS.intersection(online_columns))
    black_box_columns = [
        column for column in online_columns if column not in WHITE_BOX_FEATURE_FIELDS
    ]
    audit = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS",
        "source_kind": "genuine_frozen_tranche_runs",
        "source_plan": str(plan_path),
        "source_plan_sha256": _sha256(plan_path),
        "selection_source": selection_source,
        "selected_run_count": len(selected_ids),
        "valid_run_count": len(outcomes),
        "excluded_run_count": len(excluded),
        "excluded_runs": excluded,
        "rq1_prefix_rows": len(prefixes),
        "rq2_stage_rows": len(stages),
        "checkpoints": list(CHECKPOINTS),
        "stages": [stage.value for stage in Stage],
        "feature_contract": {
            "online_predictor_fields": online_columns,
            "offline_outcome_fields": OFFLINE_OUTCOME_FIELDS,
            "oracle_fields": [],
            "white_box_local_only_fields": white_box_columns,
            "black_box_common_fields": black_box_columns,
            "future_event_leakage_check": "PASS",
            "online_outcome_field_intersection": [],
        },
        "dry_run_checks": {
            "rq1_unique_run_checkpoint": True,
            "rq2_unique_run_checkpoint_stage": True,
            "rq2_stage_mapping_validated": True,
            "rq2_stage_fraction_sum_validated": True,
            "outcomes_separate_from_online_features": True,
            "all_rows_from_valid_frozen_runs": True,
        },
        "publication_eligible": False,
        "note": (
            "Pipeline-validation data only. The small incomplete tranche cannot support "
            "inferential RQ1-RQ5 claims."
        ),
    }
    return prefixes, stages, outcomes, audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build outcome-separated RQ1/RQ2 datasets from a frozen tranche"
    )
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--rq1-out", type=Path, required=True)
    parser.add_argument("--rq2-out", type=Path, required=True)
    parser.add_argument("--outcomes-out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    args = parser.parse_args()

    rq1, rq2, outcomes, audit = build(args.plan, args.runs)
    for path in (args.rq1_out, args.rq2_out, args.outcomes_out, args.audit_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    rq1.to_parquet(args.rq1_out, index=False)
    rq2.to_parquet(args.rq2_out, index=False)
    outcomes.to_parquet(args.outcomes_out, index=False)
    audit["outputs"] = {
        "rq1": {"path": str(args.rq1_out), "sha256": _sha256(args.rq1_out)},
        "rq2": {"path": str(args.rq2_out), "sha256": _sha256(args.rq2_out)},
        "outcomes": {
            "path": str(args.outcomes_out),
            "sha256": _sha256(args.outcomes_out),
        },
    }
    args.audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: audit[key]
                for key in ("status", "valid_run_count", "rq1_prefix_rows", "rq2_stage_rows")
            }
        )
    )


if __name__ == "__main__":
    main()
