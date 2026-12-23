from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Show and lock a high-confidence RQ4 batch")
    parser.add_argument("case_ids", nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/private/rq4_assistance"))
    args = parser.parse_args()
    if not 1 <= len(args.case_ids) <= 10:
        raise SystemExit("A batch must contain between 1 and 10 cases")
    frame = pd.read_csv(
        args.output_dir / "development_ai_suggestions.csv",
        dtype=str,
        keep_default_na=False,
    ).set_index("row_id")
    rows = []
    for case_id in args.case_ids:
        if case_id not in frame.index:
            raise SystemExit(f"Unknown case: {case_id}")
        row = frame.loc[case_id]
        if row["ai_confidence"] != "high":
            raise SystemExit(f"Batching is allowed only for HIGH-confidence cases: {case_id}")
        recommendation = json.loads(row["ai_recommendation"])
        labels = [name for name, selected in recommendation["labels"].items() if selected]
        rows.append(
            {
                "case_id": case_id,
                "source_key": row["source_key"],
                "recommended": ", ".join(labels),
                "confidence": "HIGH",
                "evidence": row["evidence_event_ids"],
                "rationale": row["ai_rationale"],
                "suggestion_sha256": hashlib.sha256(
                    row["ai_recommendation"].encode("utf-8")
                ).hexdigest(),
            }
        )
    active = {
        "case_ids": args.case_ids,
        "case_type": "development_batch",
        "presented_at_utc": datetime.now(UTC).isoformat(),
        "cases": rows,
        "allowed_responses": ["APPROVE ALL", "EDIT <case ID>", "SHOW MORE <case ID>"],
    }
    (args.output_dir / "active_batch.json").write_text(
        json.dumps(active, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "| Case ID | Recommended categories | Confidence | Key evidence IDs | One-line rationale |"
    )
    print("|---|---|---|---|---|")
    for row in rows:
        rationale = row["rationale"].replace("|", "\\|")
        print(
            f"| {row['case_id']} | {row['recommended']} | {row['confidence']} | "
            f"{row['evidence']} | {rationale} |"
        )
    print("\n[APPROVE ALL]")
    print("[EDIT <case ID>]")
    print("[SHOW MORE <case ID>]")


if __name__ == "__main__":
    main()
