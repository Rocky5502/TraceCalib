"""Build a neutral, disagreement-only RQ2 adjudication review packet."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ALLOWED_LABELS = [
    "specification",
    "retrieval",
    "planning",
    "generation",
    "execution",
    "repair",
    "other",
    "unclear_multi_causal",
]

PRIORITY_PAIRS = [
    frozenset({"unclear_multi_causal", "other"}),
    frozenset({"generation", "repair"}),
    frozenset({"retrieval", "execution"}),
    frozenset({"retrieval", "planning"}),
    frozenset({"repair", "execution"}),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def priority_group(a_label: str, b_label: str) -> int:
    pair = frozenset({a_label, b_label})
    for index, target in enumerate(PRIORITY_PAIRS, start=1):
        if pair == target:
            return index
    return 6


def compact(text: object, limit: int = 190) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def event_summary(event: dict[str, Any]) -> str:
    sequence = event.get("sequence")
    parts: list[str] = []
    for key in (
        "content_excerpt",
        "action_excerpt",
        "tool_error_excerpt",
        "retrieval_references",
    ):
        value = event.get(key)
        if isinstance(value, list):
            value = ", ".join(map(str, value[:3]))
        value = compact(value, 125)
        if value and value not in parts:
            parts.append(value)
    body = compact(" | ".join(parts), 190) or "No additional textual excerpt."
    return f"E{int(sequence):03d}: {body}" if isinstance(sequence, int) else body


def evidence_digest(
    evidence_ids: list[str], event_index: dict[str, dict[str, Any]]
) -> str:
    events = [event_index[event_id] for event_id in evidence_ids if event_id in event_index]
    if not events:
        raise ValueError("Reviewer evidence IDs do not resolve to neutral evidence")
    sequences = [int(event["sequence"]) for event in events]
    chosen = [events[0]]
    error_events = [event for event in events if event.get("tool_error_excerpt")]
    if error_events and error_events[0] not in chosen:
        chosen.append(error_events[0])
    if events[-1] not in chosen:
        chosen.append(events[-1])
    excerpts = "; ".join(event_summary(event) for event in chosen[:3])
    return (
        f"{len(events)} cited event(s), sequence {min(sequences)}–{max(sequences)}. "
        f"Selected neutral excerpts: {excerpts}"
    )


def build(
    queue_path: Path,
    payload_path: Path,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
) -> dict[str, Any]:
    queue = read_jsonl(queue_path)
    payload = read_json(payload_path)
    if len(queue) != 40:
        raise ValueError(f"Expected 40 disagreements, observed {len(queue)}")
    if any(
        row.get("adjudicated_primary")
        or row.get("adjudication_rationale")
        or row.get("adjudicator_id")
        or row.get("adjudicated_at_utc")
        or row.get("label_locked") is True
        for row in queue
    ):
        raise ValueError("Adjudication input is not blank and unlocked")

    cases = {row["packet_id"]: row for row in payload.get("cases", [])}
    event_index = {row["event_id"]: row for row in payload.get("evidence", [])}
    packet_ids = [row["packet_id"] for row in queue]
    if len(packet_ids) != len(set(packet_ids)):
        raise ValueError("Duplicate disagreement packet IDs")

    output_rows: list[dict[str, Any]] = []
    for row in queue:
        packet_id = row["packet_id"]
        case = cases.get(packet_id)
        if case is None:
            raise ValueError(f"Missing neutral case summary: {packet_id}")
        a_ids = list(row["reviewer_a_evidence_event_ids"])
        b_ids = list(row["reviewer_b_evidence_event_ids"])
        output_rows.append(
            {
                "review_order": 0,
                "priority_group": priority_group(
                    row["reviewer_a_primary"], row["reviewer_b_primary"]
                ),
                "packet_id": packet_id,
                "reviewer_a_label": row["reviewer_a_primary"],
                "reviewer_b_label": row["reviewer_b_primary"],
                "neutral_problem_summary": compact(case["neutral_case_summary"], 600),
                "reviewer_a_evidence_ids": a_ids,
                "reviewer_b_evidence_ids": b_ids,
                "neutral_evidence_comparison": (
                    f"Reviewer A: {evidence_digest(a_ids, event_index)} "
                    f"Reviewer B: {evidence_digest(b_ids, event_index)}"
                ),
                "allowed_labels": ALLOWED_LABELS,
                "adjudicated_label": "",
                "adjudication_rationale": "",
                "adjudication_confidence": "",
                "adjudicator_id": "",
                "adjudicated_at_utc": "",
                "label_locked": False,
            }
        )

    output_rows.sort(key=lambda row: (row["priority_group"], row["packet_id"]))
    for index, row in enumerate(output_rows, start=1):
        row["review_order"] = index

    return {
        "schema_version": "rq2-adjudication-review-packet-v1",
        "status": "AWAITING_HUMAN_ADJUDICATION",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "disagreement_count": len(output_rows),
        "source_annotations_immutable": True,
        "recommendation_included": False,
        "test_partition_accessed": False,
        "allowed_labels": ALLOWED_LABELS,
        "source_hashes": {
            queue_path.as_posix(): sha256(queue_path),
            payload_path.as_posix(): sha256(payload_path),
            reviewer_a_path.as_posix(): sha256(reviewer_a_path),
            reviewer_b_path.as_posix(): sha256(reviewer_b_path),
        },
        "cases": output_rows,
    }


def render_markdown(packet: dict[str, Any]) -> str:
    names = {
        1: "unclear_multi_causal vs other",
        2: "generation vs repair",
        3: "retrieval vs execution",
        4: "retrieval vs planning",
        5: "repair vs execution",
        6: "remaining disagreements",
    }
    lines = [
        "# RQ2 Adjudication Review Packet",
        "",
        "Status: **AWAITING HUMAN ADJUDICATION**",
        "",
        "Reviewer-A and Reviewer-B ledgers are immutable. This packet contains no recommended",
        "adjudication. Enter a decision only after reviewing both evidence selections.",
        "",
        "Allowed labels: " + ", ".join(packet["allowed_labels"]),
        "",
    ]
    current = None
    for case in packet["cases"]:
        if case["priority_group"] != current:
            current = case["priority_group"]
            lines.extend([f"## Priority group {current}: {names[current]}", ""])
        lines.extend(
            [
                f"### {case['review_order']:02d}. {case['packet_id']}",
                "",
                f"- Reviewer A: `{case['reviewer_a_label']}`",
                f"- Reviewer B: `{case['reviewer_b_label']}`",
                f"- Neutral problem summary: {case['neutral_problem_summary']}",
                "- Reviewer-A evidence IDs: "
                + ", ".join(f"`{value}`" for value in case["reviewer_a_evidence_ids"]),
                "- Reviewer-B evidence IDs: "
                + ", ".join(f"`{value}`" for value in case["reviewer_b_evidence_ids"]),
                f"- Neutral evidence comparison: {case['neutral_evidence_comparison']}",
                "- Adjudicated label: **[blank]**",
                "- Rationale: **[blank]**",
                "- Confidence: **[blank]**",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()
    packet = build(args.queue, args.payload, args.reviewer_a, args.reviewer_b)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.markdown_out.write_text(render_markdown(packet), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": packet["status"],
                "disagreements": packet["disagreement_count"],
                "recommendation_included": packet["recommendation_included"],
            }
        )
    )


if __name__ == "__main__":
    main()
