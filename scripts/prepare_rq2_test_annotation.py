"""Prepare blinded RQ2 TEST failure-stage annotation packets after model lock.

The prediction artifact is hash-verified but never opened. TEST outcomes are read
only after that verification and only to apply the frozen unresolved-trajectory
target rule. Reviewer-visible material excludes identities, outcomes, model
predictions, uncertainty values, and AI recommendations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.prepare_rq2_stage_annotation import (
    PRIMARY_LABELS,
    REVIEW_FIELDS,
    SECONDARY_LABELS,
    _assert_visible_payload_safe,
    _compact,
    _evidence_cards,
    _find_problem,
    _neutral_event,
    _sha256,
    _stable_key,
)

SCHEMA_VERSION = "rq2-test-stage-annotation-packets-v1"
SELECTION_SALT = "tracecalib-rq2-test-reviewer-a-order-v1"
REVIEWER_B_SALT = "tracecalib-rq2-test-reviewer-b-order-v1"


def prepare(
    features_path: Path,
    accepted_manifest_path: Path,
    outcomes_path: Path,
    model_lock_path: Path,
    runs_root: Path,
    task_dataset_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    lock = json.loads(model_lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "MODEL_AND_ALL_TEST_FEATURE_PREDICTIONS_LOCKED_TEST_LABELS_UNSEEN":
        raise ValueError("RQ2 TEST model/prediction lock is not in the required frozen state")
    prediction_record = lock["artifacts"]["test_predictions_locked"]
    prediction_path = Path(prediction_record["path"])
    if not prediction_path.is_absolute():
        prediction_path = model_lock_path.parents[3] / prediction_path
    if _sha256(prediction_path) != prediction_record["sha256"]:
        raise ValueError("locked TEST prediction artifact hash mismatch")

    columns = [
        "run_id", "task_id", "repository", "partition", "model_id",
        "model_revision", "agent_id", "condition", "checkpoint",
    ]
    features = pd.read_parquet(features_path, columns=columns)
    selected = features.loc[features["partition"].eq("test")].copy()
    selected = selected.sort_values(["run_id", "checkpoint"]).drop_duplicates("run_id", keep="last")
    accepted = json.loads(accepted_manifest_path.read_text(encoding="utf-8"))
    accepted_ids = set(map(str, accepted["run_ids"]))
    if not set(selected["run_id"].astype(str)).issubset(accepted_ids):
        raise ValueError("TEST feature rows are not all accepted-valid runs")

    outcomes = pd.read_parquet(outcomes_path, columns=["run_id", "resolved"])
    if outcomes["run_id"].duplicated().any():
        raise ValueError("duplicate TEST outcome run_id")
    selected = selected.merge(outcomes, on="run_id", how="left", validate="one_to_one")
    if selected["resolved"].isna().any():
        raise ValueError("missing TEST outcomes after frozen prediction lock")
    selected = selected.loc[~selected["resolved"].astype(bool)].copy()
    if len(selected) != 138:
        raise ValueError(f"expected 138 unresolved TEST trajectories, found {len(selected)}")

    selected["selection_key"] = selected["run_id"].astype(str).map(
        lambda value: _stable_key(SELECTION_SALT, value)
    )
    selected = selected.sort_values("selection_key").reset_index(drop=True)
    b_order = {
        run_id: position
        for position, run_id in enumerate(
            sorted(
                selected["run_id"].astype(str),
                key=lambda value: _stable_key(REVIEWER_B_SALT, value),
            ),
            start=1,
        )
    }
    tasks = pd.read_parquet(task_dataset_path, columns=["instance_id", "problem_statement"])
    task_statements = {
        str(row.instance_id): _compact(row.problem_statement, limit=1200)
        for row in tasks.itertuples(index=False)
    }

    cases: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    cards: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    trace_counts: list[int] = []
    for index, row in selected.iterrows():
        packet_id = f"RQ2-TEST-{index + 1:04d}"
        run_id = str(row["run_id"])
        trace_path = runs_root / run_id / "normalized_trace.jsonl"
        native_path = runs_root / run_id / "native_trajectory.json"
        if not trace_path.is_file() or not native_path.is_file():
            raise FileNotFoundError(f"missing trajectory sources for {run_id}")
        trace = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        native = json.loads(native_path.read_text(encoding="utf-8"))
        identities = [
            run_id, str(row["task_id"]), str(row["repository"]),
            str(row["model_id"]), str(row["model_revision"]),
            str(row["agent_id"]), str(row["condition"]),
        ]
        packet_events = []
        for position, event in enumerate(trace, start=1):
            neutral = _neutral_event(packet_id, position, event)
            for key, value in list(neutral.items()):
                if isinstance(value, str):
                    for identity in sorted(filter(None, identities), key=len, reverse=True):
                        value = value.replace(identity, "[blinded]")
                    neutral[key] = value
            packet_events.append(neutral)
        packet_cards = _evidence_cards(packet_id, trace, native, identities)
        evidence.extend(packet_events)
        cards.extend(packet_cards)
        trace_counts.append(len(packet_events))
        cases.append(
            {
                "packet_id": packet_id,
                "reviewer_a_order": index + 1,
                "reviewer_b_order": b_order[run_id],
                "neutral_case_summary": (
                    task_statements.get(str(row["task_id"])) or _find_problem(native)
                ),
                "evidence_event_count": len(packet_events),
                **{field: "" for field in REVIEW_FIELDS},
            }
        )
        records.append(
            {
                "packet_id": packet_id,
                "run_id": run_id,
                "task_id": str(row["task_id"]),
                "reviewer_a_order": index + 1,
                "reviewer_b_order": b_order[run_id],
                "normalized_trace_sha256": _sha256(trace_path),
                "native_trajectory_sha256": _sha256(native_path),
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "review_title": "RQ2 sealed TEST blinded stage annotation",
        "review_state": "HUMAN LABELS EMPTY — predictions locked before packet construction",
        "review_unit": (
            "One unresolved accepted TEST trajectory; assign its dominant actionable "
            "failure-risk stage."
        ),
        "research_status": (
            "SEALED TEST HUMAN LABEL COLLECTION; no result is present in this workbook."
        ),
        "evidence_cards_for_b": True,
        "primary_labels": list(PRIMARY_LABELS),
        "secondary_labels": list(SECONDARY_LABELS),
        "cases": cases,
        "evidence": evidence,
        "evidence_cards": cards,
    }
    _assert_visible_payload_safe(payload)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "FROZEN_TEST_FAILURE_CENSUS_AFTER_PREDICTION_LOCK",
        "prediction_artifact_opened": False,
        "prediction_hash_verified": True,
        "prediction_sha256": prediction_record["sha256"],
        "model_lock_path": model_lock_path.as_posix(),
        "model_lock_sha256": _sha256(model_lock_path),
        "outcomes_path": outcomes_path.as_posix(),
        "outcomes_sha256": _sha256(outcomes_path),
        "packet_count": len(records),
        "records": records,
    }
    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "packet_count": len(cases),
        "evidence_event_count": len(evidence),
        "evidence_card_count": len(cards),
        "events_per_packet": {
            "minimum": min(trace_counts),
            "maximum": max(trace_counts),
            "median": float(pd.Series(trace_counts).median()),
        },
        "checks": {
            "prediction_lock_verified_before_outcomes_read": True,
            "prediction_values_not_read": True,
            "unresolved_test_only": True,
            "packet_count_138": len(cases) == 138,
            "unique_packet_ids": len({c["packet_id"] for c in cases}) == 138,
            "reviewer_b_order_is_permutation": (
                sorted(c["reviewer_b_order"] for c in cases) == list(range(1, 139))
            ),
            "all_human_fields_blank": all(
                c[field] == "" for c in cases for field in REVIEW_FIELDS
            ),
            "reviewer_visible_forbidden_keys_absent": True,
        },
    }
    return manifest, audit, payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--accepted-manifest", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--model-lock", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--task-dataset", type=Path, required=True)
    parser.add_argument("--private-output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest, audit, payload = prepare(
        args.features, args.accepted_manifest, args.outcomes, args.model_lock,
        args.runs_root, args.task_dataset,
    )
    args.private_output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (
        ("sampling_manifest.json", manifest),
        ("coverage_audit.json", audit),
        ("workbook_payload.json", payload),
    ):
        (args.private_output_dir / name).write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "packets": audit["packet_count"],
                "events": audit["evidence_event_count"],
                "status": audit["status"],
            }
        )
    )


if __name__ == "__main__":
    main()
