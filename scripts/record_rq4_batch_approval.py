from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from tracecalib.rq4.approval import record_development_or_actor_decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Record explicit approval of the active RQ4 batch")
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
    if active.get("case_type") != "development_batch":
        raise SystemExit("No active Development batch")
    approved_at = datetime.now(UTC).isoformat()
    results = []
    for case_id in active["case_ids"]:
        results.append(
            record_development_or_actor_decision(
                case_id,
                "approve",
                args.reviewer,
                args.output_dir,
                args.actor,
                args.development,
                approval_timestamp=approved_at,
            )
        )
    receipt = {
        "human_decision": "APPROVE ALL",
        "case_ids": active["case_ids"],
        "human_reviewer": args.reviewer,
        "human_reviewed_at_utc": approved_at,
        "records": results,
    }
    (args.output_dir / "last_batch_approval_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    active["status"] = "APPROVED"
    active["approved_at_utc"] = approved_at
    active_path.write_text(json.dumps(active, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
