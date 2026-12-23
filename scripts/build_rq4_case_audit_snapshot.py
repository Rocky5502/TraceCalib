from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consolidate an RQ4 case audit without rewriting history"
    )
    parser.add_argument("case_id")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/private/rq4_assistance"))
    args = parser.parse_args()
    revisions = [
        record
        for record in read_jsonl(args.output_dir / "ai_suggestion_revision_audit.jsonl")
        if record.get("case_id") == args.case_id
    ]
    decisions = [
        record
        for record in read_jsonl(args.output_dir / "human_approval_audit.jsonl")
        if record.get("case_id") == args.case_id
    ]
    if not decisions:
        raise SystemExit(f"No human decision exists for {args.case_id}")
    snapshot = {
        "case_id": args.case_id,
        "audit_model": {
            "ai_suggestion_history_is_append_only": True,
            "human_final_label_is_official": True,
            "ai_recommendation_is_not_ground_truth": True,
        },
        "ai_suggestion_revisions": revisions,
        "final_human_decision": decisions[-1],
        "evidence_event_ids": (
            revisions[-1].get("previous_suggestion", {}).get("evidence_event_ids", "")
            if revisions
            else ""
        ),
        "ambiguity_note": (
            revisions[-1].get("previous_suggestion", {}).get("potential_ambiguity", "")
            if revisions
            else ""
        ),
    }
    path = args.output_dir / f"{args.case_id}_complete_audit.json"
    path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
