from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from tracecalib.rq4.approval import record_development_or_actor_decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Approve selected cases from the active RQ4 batch")
    parser.add_argument("case_ids", nargs="+")
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/private/rq4_assistance"))
    parser.add_argument(
        "--actor",
        type=Path,
        default=Path("artifacts/private/aidev_actor_validation_packet.csv"),
    )
    parser.add_argument(
        "--development",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_development_annotations.csv"),
    )
    args = parser.parse_args()
    active_path = args.output_dir / "active_batch.json"
    active = json.loads(active_path.read_text(encoding="utf-8"))
    active_ids = set(active.get("case_ids", []))
    requested_ids = set(args.case_ids)
    if not requested_ids or not requested_ids.issubset(active_ids):
        raise SystemExit("Every selected case must belong to the active batch")
    approved_at = datetime.now(UTC).isoformat()
    results = [
        record_development_or_actor_decision(
            case_id,
            "approve",
            args.reviewer,
            args.output_dir,
            args.actor,
            args.development,
            approval_timestamp=approved_at,
        )
        for case_id in args.case_ids
    ]
    remaining = [case_id for case_id in active["case_ids"] if case_id not in requested_ids]
    receipt = {
        "human_decision": "APPROVE SELECTED",
        "case_ids": args.case_ids,
        "excluded_case_ids": remaining,
        "human_reviewer": args.reviewer,
        "human_reviewed_at_utc": approved_at,
        "records": results,
    }
    receipt_path = args.output_dir / f"selected_batch_receipt_{approved_at.replace(':', '-')}.json"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    active["status"] = "PARTIALLY_APPROVED" if remaining else "APPROVED"
    active["approved_case_ids"] = args.case_ids
    active["remaining_case_ids"] = remaining
    active["approval_timestamp_utc"] = approved_at
    active_path.write_text(json.dumps(active, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
