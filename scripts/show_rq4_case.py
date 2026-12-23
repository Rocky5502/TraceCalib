from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tracecalib.rq4.approval import CATEGORIES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render one RQ4 approval case and lock its identity"
    )
    parser.add_argument("case_id")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/private/rq4_assistance"))
    args = parser.parse_args()
    case_type = "actor" if args.case_id.startswith("ACTOR-") else "development"
    filename = (
        "actor_ai_suggestions.csv" if case_type == "actor" else "development_ai_suggestions.csv"
    )
    frame = pd.read_csv(args.output_dir / filename, dtype=str, keep_default_na=False)
    match = frame.loc[frame["row_id"].eq(args.case_id)]
    if len(match) != 1:
        raise SystemExit(f"Case not found uniquely: {args.case_id}")
    row = match.iloc[0]
    recommendation = json.loads(row["ai_recommendation"])
    evidence = json.loads(row["supporting_evidence_json"])
    presented_at = datetime.now(UTC).isoformat()
    active = {
        "case_id": args.case_id,
        "case_type": case_type,
        "source_key": row["source_key"],
        "presented_at_utc": presented_at,
        "suggestion_sha256": hashlib.sha256(row["ai_recommendation"].encode("utf-8")).hexdigest(),
        "allowed_responses": ["A", "E", "U", "S"],
    }
    (args.output_dir / "active_case.json").write_text(
        json.dumps(active, indent=2) + "\n", encoding="utf-8"
    )

    print(f"CASE {args.case_id}\n")
    print("Your recommendation:")
    if case_type == "actor":
        print(f"- actor/manual_label: {recommendation['manual_label']}")
    else:
        print("- actor/manual_label: not applicable (Development case)")
        print("- uncertainty categories:")
        for category in CATEGORIES:
            print(f"  {category}: {str(recommendation['labels'][category]).upper()}")
    print("\nSupporting evidence:")
    if evidence:
        for event in evidence:
            print(f"- {event['event_id']}: {event['excerpt']}")
    else:
        print("- no discussion event text was available")
    print("\nReasoning:")
    print(row["ai_rationale"])
    print("\nConfidence:")
    print(row["ai_confidence"].upper())
    print("\nPotential ambiguity:")
    print(row["potential_ambiguity"])
    print("\n[A] APPROVE")
    print("[E] EDIT")
    print("[U] UNCLEAR")
    print("[S] SHOW MORE EVIDENCE")


if __name__ == "__main__":
    main()
