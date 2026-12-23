"""Prepare blinded, outcome-independent RQ2 stage-annotation packets.

This module deliberately never opens the outcomes artifact.  It creates a private
custodian mapping plus a reviewer-visible JSON payload consumed by artifact-tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_VERSION = "rq2-stage-annotation-packets-v1"
SELECTION_SALT = "tracecalib-rq2-stage-census-v1"
REVIEWER_B_SALT = "tracecalib-rq2-reviewer-b-order-v1"
ALLOWED_PARTITIONS = frozenset({"train", "calibration"})
PRIMARY_LABELS = (
    "specification",
    "retrieval",
    "planning",
    "generation",
    "execution",
    "repair",
    "other",
    "unclear_multi_causal",
)
SECONDARY_LABELS = PRIMARY_LABELS[:-1]
REVIEW_FIELDS = (
    "primary_stage",
    "secondary_stages",
    "evidence_event_ids",
    "rationale",
    "confidence",
    "unclear_reason",
    "reviewer_id",
    "reviewed_at_utc",
    "label_locked",
)


def _redact_identity(text: str, values: list[str]) -> str:
    redacted = text
    for value in sorted((value for value in values if value), key=len, reverse=True):
        redacted = redacted.replace(value, "[blinded]")
    redacted = re.sub(r"\b(?:hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,})\b", "[secret]", redacted)
    return redacted
FORBIDDEN_VISIBLE_KEYS = frozenset(
    {
        "run_id",
        "task_id",
        "repository",
        "partition",
        "model_id",
        "model_revision",
        "agent_id",
        "condition",
        "resolved",
        "status",
        "prediction",
        "ai_recommendation",
        "gold_patch",
        "test_patch",
        "uncertainty",
        "stage",
        "diff_ref",
        "test_signature",
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_key(salt: str, value: str) -> str:
    return hashlib.sha256(f"{salt}|{value}".encode()).hexdigest()


def _compact(text: object, *, limit: int) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _extract_problem(text: str) -> str | None:
    patterns = (
        r"<pr_description>\s*(?:Consider the following PR description:\s*)?"
        r"(.*?)\s*</pr_description>",
        r"### GitHub Problem Description ###\s*(.*?)"
        r"(?:\s*###\s*\n\s*### Repository Structure ###|"
        r"\s*### Repository Structure ###)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            return _compact(match.group(1), limit=1200)
    return None


def _find_problem(native: Any) -> str:
    if isinstance(native, dict) and isinstance(native.get("messages"), list):
        for message in native["messages"]:
            if isinstance(message, dict) and message.get("role") == "user":
                extracted = _extract_problem(str(message.get("content", "")))
                if extracted and extracted != "{{task}}":
                    return extracted
    candidates: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            if "<pr_description>" in value or "GitHub Problem Description" in value:
                candidates.append(value)
        elif isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(native)
    for candidate in candidates:
        extracted = _extract_problem(candidate)
        if extracted and extracted != "{{task}}":
            return extracted
    return "Task statement unavailable in the reviewer-safe trajectory extract."


def _neutral_event(packet_id: str, position: int, event: dict[str, Any]) -> dict[str, Any]:
    refs = event.get("retrieval_refs")
    if not isinstance(refs, list):
        refs = []
    progress = event.get("progress")
    return {
        "packet_id": packet_id,
        "event_id": f"{packet_id}-E{position:03d}",
        "sequence": position,
        "progress_percent": round(float(progress) * 100, 1)
        if isinstance(progress, (int, float))
        else None,
        "event_type": _compact(event.get("event_type"), limit=80),
        "tool_name": _compact(event.get("tool_name"), limit=80),
        "action_excerpt": _compact(event.get("action"), limit=500),
        "retrieval_references": _compact("; ".join(map(str, refs)), limit=600),
        "tool_error_excerpt": _compact(event.get("tool_error"), limit=500),
    }


def _native_response_for_event(
    native: dict[str, Any], event: dict[str, Any], occurrence: int
) -> str:
    event_type = str(event.get("event_type", ""))
    if isinstance(native.get("messages"), list):
        native_index = (event.get("metadata") or {}).get("native_index")
        if isinstance(native_index, int) and 0 <= native_index < len(native["messages"]):
            message = native["messages"][native_index]
            if not isinstance(message, dict):
                return ""
            content = str(message.get("content", ""))
            if message.get("role") == "assistant":
                match = re.search(r"THOUGHT:\s*(.*?)(?:```|$)", content, flags=re.DOTALL)
                return _compact(match.group(1) if match else content, limit=700)
            if message.get("role") == "user" and "<returncode>" in content:
                cleaned = re.sub(
                    r"</?(?:returncode|output|warning)>", " ", content
                )
                return _compact(cleaned, limit=700)
        return ""

    localization = native.get("localization") or {}
    repair = native.get("repair") or {}
    value: Any = ""
    if event_type == "file_localization":
        value = (localization.get("file_traj") or {}).get("response", "")
    elif event_type == "related_elements":
        trajectories = localization.get("related_loc_traj") or []
        if occurrence < len(trajectories):
            value = trajectories[occurrence].get("response", "")
    elif event_type == "localization":
        responses = (localization.get("edit_loc_traj") or {}).get("response", [])
        if not isinstance(responses, list):
            responses = [responses]
        if occurrence < len(responses):
            value = responses[occurrence]
    elif event_type == "repair":
        trajectories = repair.get("traj") or []
        if occurrence < len(trajectories):
            value = trajectories[occurrence].get("response", "")
    text = str(value or "")
    if event_type == "repair" and "```" in text:
        text = text.split("```", 1)[0] + " [candidate patch text withheld]"
    return _compact(text, limit=700)


def _card_description(event_type: str) -> str:
    return {
        "file_localization": "Candidate files were enumerated.",
        "related_elements": "Potentially related symbols or code areas were enumerated.",
        "localization": "A candidate edit location was identified.",
        "repair": "A candidate change rationale was produced; patch text is withheld.",
        "assistant": "The trajectory produced a tool command after its trace text.",
        "observation": "The tool returned observable feedback.",
    }.get(event_type, f"A chronological {event_type or 'trajectory'} event was recorded.")


def _evidence_cards(
    packet_id: str,
    trace: list[dict[str, Any]],
    native: dict[str, Any],
    identity_values: list[str],
) -> list[dict[str, Any]]:
    occurrences: Counter[str] = Counter()
    cards: list[dict[str, Any]] = []
    for position, event in enumerate(trace, start=1):
        event_type = str(event.get("event_type", ""))
        occurrence = occurrences[event_type]
        occurrences[event_type] += 1
        if event_type in {"system", "user", "uncertainty_probe"}:
            continue
        native_text = _native_response_for_event(native, event, occurrence)
        neutral = _neutral_event(packet_id, position, event)
        fields = {
            "packet_id": packet_id,
            "event_id": neutral["event_id"],
            "sequence": neutral["sequence"],
            "progress_percent": neutral["progress_percent"],
            "event_description": _card_description(event_type),
            "trace_text": native_text,
            "tool_call": neutral["action_excerpt"],
            "retrieval_references": neutral["retrieval_references"],
            "observable_feedback": neutral["tool_error_excerpt"],
        }
        cards.append(
            {
                key: _redact_identity(str(value), identity_values)
                if isinstance(value, str)
                else value
                for key, value in fields.items()
            }
        )
    return cards


def _assert_visible_payload_safe(payload: dict[str, Any]) -> None:
    def walk(value: Any, trail: str = "root") -> None:
        if isinstance(value, dict):
            leaked = FORBIDDEN_VISIBLE_KEYS.intersection(value)
            if leaked:
                raise ValueError(
                    f"reviewer-visible payload leaks keys at {trail}: {sorted(leaked)}"
                )
            for key, child in value.items():
                walk(child, f"{trail}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{trail}[{index}]")

    walk(payload)
    for case in payload["cases"]:
        for field in REVIEW_FIELDS:
            if case[field] not in ("", None):
                raise ValueError(f"human field {field} must be blank in {case['packet_id']}")


def prepare(
    features_path: Path,
    accepted_manifest_path: Path,
    runs_root: Path,
    task_dataset_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return custodian manifest, coverage audit, workbook payload, and first-ten view."""
    columns = [
        "run_id",
        "task_id",
        "repository",
        "partition",
        "model_id",
        "agent_id",
        "condition",
        "checkpoint",
    ]
    features = pd.read_parquet(features_path, columns=columns)
    feature_scope = features.loc[features["partition"].isin(ALLOWED_PARTITIONS)].copy()
    selected = feature_scope.copy()
    selected = selected.drop_duplicates("run_id")
    if set(selected["partition"]) != ALLOWED_PARTITIONS:
        raise ValueError("both TRAIN and CALIBRATION must be represented")

    accepted = json.loads(accepted_manifest_path.read_text(encoding="utf-8"))
    accepted_ids = set(map(str, accepted["run_ids"]))
    if not set(selected["run_id"].astype(str)).issubset(accepted_ids):
        raise ValueError("selected feature rows are not all in the frozen accepted manifest")

    selected["selection_key"] = selected["run_id"].astype(str).map(
        lambda value: _stable_key(SELECTION_SALT, value)
    )
    selected = selected.sort_values("selection_key").reset_index(drop=True)
    task_statements: dict[str, str] = {}
    if task_dataset_path is not None:
        task_rows = pd.read_parquet(
            task_dataset_path, columns=["instance_id", "problem_statement"]
        )
        task_statements = {
            str(row.instance_id): _compact(row.problem_statement, limit=1200)
            for row in task_rows.itertuples(index=False)
        }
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

    cases: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    evidence_cards: list[dict[str, Any]] = []
    card_audits: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    trace_counts: list[int] = []
    stage_position_counts: Counter[str] = Counter()
    missing_sources: list[str] = []
    for index, row in selected.iterrows():
        packet_id = f"RQ2-PKT-{index + 1:04d}"
        run_id = str(row["run_id"])
        run_dir = runs_root / run_id
        trace_path = run_dir / "normalized_trace.jsonl"
        native_path = run_dir / "native_trajectory.json"
        if not trace_path.is_file() or not native_path.is_file():
            missing_sources.append(run_id)
            continue
        trace = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        stage_position_counts.update(str(event.get("stage", "missing")) for event in trace)
        native = json.loads(native_path.read_text(encoding="utf-8"))
        packet_events = [
            _neutral_event(packet_id, position, event)
            for position, event in enumerate(trace, start=1)
        ]
        evidence.extend(packet_events)
        trace_counts.append(len(packet_events))
        cases.append(
            {
                "packet_id": packet_id,
                "reviewer_a_order": index + 1,
                "reviewer_b_order": b_order[run_id],
                "neutral_case_summary": task_statements.get(str(row["task_id"]))
                or _find_problem(native),
                "evidence_event_count": len(packet_events),
                **{field: "" for field in REVIEW_FIELDS},
            }
        )
        if index < 10:
            identity_values = [
                run_id,
                str(row["model_id"]),
                str(row["agent_id"]),
                str(row["condition"]),
            ]
            packet_cards = _evidence_cards(
                packet_id, trace, native, identity_values
            )
            evidence_cards.extend(packet_cards)
            informative = sum(
                bool(
                    card["trace_text"]
                    or card["tool_call"]
                    or card["retrieval_references"]
                    or card["observable_feedback"]
                )
                for card in packet_cards
            )
            card_audits.append(
                {
                    "packet_id": packet_id,
                    "question": (
                        "What is the dominant actionable uncertainty/failure-risk "
                        "stage evidenced in this trajectory?"
                    ),
                    "chronological_card_count": len(packet_cards),
                    "informative_card_count": informative,
                    "trace_text_cards": sum(bool(card["trace_text"]) for card in packet_cards),
                    "tool_call_cards": sum(bool(card["tool_call"]) for card in packet_cards),
                    "observable_feedback_cards": sum(
                        bool(card["observable_feedback"]) for card in packet_cards
                    ),
                    "reviewability": (
                        "REVIEWABLE"
                        if informative >= 3
                        and any(
                            card["trace_text"]
                            or card["tool_call"]
                            or card["observable_feedback"]
                            for card in packet_cards
                        )
                        else "INSUFFICIENT_EVIDENCE_FOR_HUMAN_STAGE_LABEL"
                    ),
                    "repair_source": "native and normalized trajectory only",
                }
            )
        records.append(
            {
                "packet_id": packet_id,
                "run_id": run_id,
                "task_id": str(row["task_id"]),
                "repository": str(row["repository"]),
                "partition": str(row["partition"]),
                "reviewer_a_order": index + 1,
                "reviewer_b_order": b_order[run_id],
                "normalized_trace_sha256": _sha256(trace_path),
                "native_trajectory_sha256": _sha256(native_path),
            }
        )
    if missing_sources:
        raise FileNotFoundError(f"missing packet sources for {len(missing_sources)} runs")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "workbook_state": "BLINDED_HUMAN_LABELS_EMPTY",
        "primary_labels": list(PRIMARY_LABELS),
        "secondary_labels": list(SECONDARY_LABELS),
        "cases": cases,
        "evidence": evidence,
        "evidence_cards": evidence_cards,
        "first_ten_card_audit": card_audits,
    }
    _assert_visible_payload_safe(payload)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "FROZEN_OUTCOME_INDEPENDENT_CENSUS",
        "sampling_kind": "census_all_accepted_train_calibration_trajectories",
        "selection_salt_sha256": hashlib.sha256(SELECTION_SALT.encode()).hexdigest(),
        "reviewer_b_order_salt_sha256": hashlib.sha256(REVIEWER_B_SALT.encode()).hexdigest(),
        "selection_fields": ["accepted_manifest_membership", "partition", "run_id_hash"],
        "outcome_artifacts_read": False,
        "excluded_partition": "test",
        "source": {
            "accepted_manifest_path": accepted_manifest_path.as_posix(),
            "accepted_manifest_sha256": _sha256(accepted_manifest_path),
            "feature_path": features_path.as_posix(),
            "feature_sha256": _sha256(features_path),
            "task_dataset_path": task_dataset_path.as_posix() if task_dataset_path else None,
            "task_dataset_sha256": _sha256(task_dataset_path) if task_dataset_path else None,
        },
        "packet_count": len(records),
        "records": records,
    }
    by_partition = selected.groupby("partition")["run_id"].nunique().to_dict()
    def counts(column: str) -> dict[str, int]:
        values = selected.groupby(column)["run_id"].nunique().to_dict()
        return {str(key): int(value) for key, value in values.items()}

    def max_share(values: dict[str, int]) -> float:
        return round(max(values.values()) / len(selected), 6) if values else 0.0

    model_counts = counts("model_id")
    agent_counts = counts("agent_id")
    condition_counts = counts("condition")
    repository_counts = counts("repository")
    combo_counts = {
        " | ".join(map(str, key)): int(group["run_id"].nunique())
        for key, group in selected.groupby(["model_id", "agent_id", "condition"])
    }
    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "scope": "accepted TRAIN+CALIBRATION census only",
        "packet_count": len(cases),
        "partition_counts": {str(key): int(value) for key, value in by_partition.items()},
        "task_count": int(selected["task_id"].nunique()),
        "repository_count": int(selected["repository"].nunique()),
        "evidence_event_count": len(evidence),
        "events_per_packet": {
            "minimum": min(trace_counts),
            "maximum": max(trace_counts),
            "median": float(pd.Series(trace_counts).median()),
        },
        "custodian_only_coverage": {
            "models": model_counts,
            "agents": agent_counts,
            "conditions": condition_counts,
            "repositories": repository_counts,
            "checkpoints": {
                str(key): int(value)
                for key, value in feature_scope.groupby("checkpoint")["run_id"].nunique().items()
            },
            "normalized_event_stage_positions": dict(sorted(stage_position_counts.items())),
            "model_agent_condition_cells": combo_counts,
        },
        "dominance_diagnostics": {
            "largest_model_share": max_share(model_counts),
            "largest_agent_share": max_share(agent_counts),
            "largest_condition_share": max_share(condition_counts),
            "largest_repository_share": max_share(repository_counts),
            "largest_model_agent_condition_cell_share": max_share(combo_counts),
            "sampling_used_prediction_correctness": False,
        },
        "checks": {
            "accepted_manifest_membership": True,
            "train_calibration_only": set(by_partition) == ALLOWED_PARTITIONS,
            "outcome_independent_selection": True,
            "outcome_artifact_read": False,
            "all_sources_present": not missing_sources,
            "unique_packet_ids": len({case["packet_id"] for case in cases}) == len(cases),
            "reviewer_b_order_is_permutation": sorted(case["reviewer_b_order"] for case in cases)
            == list(range(1, len(cases) + 1)),
            "human_label_fields_blank": True,
            "reviewer_visible_forbidden_keys_absent": True,
            "test_partition_absent": "test" not in by_partition,
        },
        "reviewer_visible_exclusions": sorted(FORBIDDEN_VISIBLE_KEYS),
        "note": "PIPELINE_VALIDATION_ONLY; no human labels, outcome reads, or inferential claims.",
    }
    first_ten = {
        "status": "NEUTRAL_REVIEWER_A_QUEUE",
        "cases": [
            {
                "packet_id": case["packet_id"],
                "neutral_case_summary": case["neutral_case_summary"],
                "evidence_event_count": case["evidence_event_count"],
                "important_evidence_event_ids": [
                    event["event_id"]
                    for event in evidence
                    if event["packet_id"] == case["packet_id"]
                    and (
                        event["action_excerpt"]
                        or event["retrieval_references"]
                        or event["tool_error_excerpt"]
                    )
                ][:3]
                or [
                    event["event_id"]
                    for event in evidence
                    if event["packet_id"] == case["packet_id"]
                ][:3],
            }
            for case in sorted(cases, key=lambda item: item["reviewer_a_order"])[:10]
        ],
    }
    return manifest, audit, payload, first_ten


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--accepted-manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--task-dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest, audit, payload, first_ten = prepare(
        args.features, args.accepted_manifest, args.runs_root, args.task_dataset
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (
        ("sampling_manifest.json", manifest),
        ("coverage_audit.json", audit),
        ("workbook_payload.json", payload),
        ("reviewer_a_first10.json", first_ten),
    ):
        (args.output_dir / name).write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "packets": audit["packet_count"],
                "events": audit["evidence_event_count"],
                "partitions": audit["partition_counts"],
                "status": audit["status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
