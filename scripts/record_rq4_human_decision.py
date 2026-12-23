from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracecalib.rq4.approval import record_development_or_actor_decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Record an explicit RQ4 human approval decision")
    parser.add_argument("case_id")
    parser.add_argument("decision", choices=("approve", "edit", "unclear"))
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--edited-json", default="")
    parser.add_argument("--unclear-reason", default="Human reviewer selected UNCLEAR.")
    parser.add_argument("--human-reason", default="")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/private/rq4_assistance"))
    parser.add_argument(
        "--actor", type=Path, default=Path("artifacts/private/aidev_actor_validation_packet.csv")
    )
    parser.add_argument(
        "--development",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_development_annotations.csv"),
    )
    args = parser.parse_args()
    edited = json.loads(args.edited_json) if args.edited_json else None
    result = record_development_or_actor_decision(
        args.case_id,
        args.decision,
        args.reviewer,
        args.output_dir,
        args.actor,
        args.development,
        edited,
        args.unclear_reason,
        human_reason=args.human_reason,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
