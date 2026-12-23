"""Append explicit human RQ2 adjudication decisions without mutating reviewer ledgers."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_LABELS = {
    "specification",
    "retrieval",
    "planning",
    "generation",
    "execution",
    "repair",
    "other",
    "unclear_multi_causal",
}
ALLOWED_CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def validate_and_build(
    decisions: list[dict[str, Any]],
    queue: list[dict[str, Any]],
    existing: list[dict[str, Any]],
    *,
    reviewed_at_utc: str,
    queue_sha256: str,
) -> list[dict[str, Any]]:
    queue_by_id = {str(row["packet_id"]): row for row in queue}
    existing_ids = {str(row["packet_id"]) for row in existing}
    submitted_ids = [str(row.get("packet_id", "")) for row in decisions]
    if len(submitted_ids) != len(set(submitted_ids)):
        raise ValueError("duplicate packet IDs in submitted adjudication decisions")
    records = []
    for decision in decisions:
        packet_id = str(decision.get("packet_id", ""))
        if packet_id not in queue_by_id:
            raise ValueError(f"packet is not in the disagreement queue: {packet_id}")
        if packet_id in existing_ids:
            raise ValueError(f"packet is already adjudicated and immutable: {packet_id}")
        label = str(decision.get("adjudicated_label", ""))
        confidence = str(decision.get("confidence", "")).upper()
        rationale = str(decision.get("rationale", "")).strip()
        adjudicator = str(decision.get("adjudicator_id", "")).strip()
        if label not in ALLOWED_LABELS:
            raise ValueError(f"unsupported adjudicated label for {packet_id}: {label}")
        if confidence not in ALLOWED_CONFIDENCE:
            raise ValueError(f"unsupported confidence for {packet_id}: {confidence}")
        if not rationale or not adjudicator:
            raise ValueError(f"rationale and adjudicator identity are required for {packet_id}")
        source = queue_by_id[packet_id]
        records.append(
            {
                "schema_version": "rq2-human-adjudication-v1",
                "packet_id": packet_id,
                "reviewer_a_primary": source["reviewer_a_primary"],
                "reviewer_b_primary": source["reviewer_b_primary"],
                "adjudicated_label": label,
                "confidence": confidence,
                "rationale": rationale,
                "adjudicator_id": adjudicator,
                "adjudicated_at_utc": reviewed_at_utc,
                "label_locked": True,
                "recommendation_exposed": False,
                "reviewer_ledgers_modified": False,
                "source_queue_sha256": queue_sha256,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument(
        "--queue",
        type=Path,
        default=ROOT / "artifacts/analysis/rq2_stage_agreement/adjudication_queue.jsonl",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=ROOT / "artifacts/private/rq2_stage_annotations/adjudication_ledger.jsonl",
    )
    args = parser.parse_args()
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    if not isinstance(decisions, list) or not decisions:
        raise ValueError("decisions input must be a non-empty JSON list")
    queue = load_jsonl(args.queue)
    existing = load_jsonl(args.ledger)
    records = validate_and_build(
        decisions,
        queue,
        existing,
        reviewed_at_utc=datetime.now(UTC).isoformat(),
        queue_sha256=sha256(args.queue),
    )
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps({"locked_now": len(records), "locked_total": len(existing) + len(records)}))


if __name__ == "__main__":
    main()
