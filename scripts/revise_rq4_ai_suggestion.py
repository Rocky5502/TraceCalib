from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tracecalib.rq4.approval import validate_category_labels


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Audit and save a researcher-refined AI suggestion"
    )
    parser.add_argument("case_id")
    parser.add_argument("--labels-json", required=True)
    parser.add_argument("--primary-category", required=True)
    parser.add_argument("--confidence", choices=("high", "medium", "low"), required=True)
    parser.add_argument("--evidence-event-ids", required=True)
    parser.add_argument("--rationale", required=True)
    parser.add_argument("--potential-ambiguity", default="none")
    parser.add_argument("--codebook-rule", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/private/rq4_assistance"))
    args = parser.parse_args()
    labels = validate_category_labels(json.loads(args.labels_json))
    primary = args.primary_category.casefold()
    if not labels.get(primary, False):
        raise SystemExit("primary-category must be a selected category")
    path = args.output_dir / "development_ai_suggestions.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    mask = frame["row_id"].eq(args.case_id)
    if mask.sum() != 1:
        raise SystemExit(f"Case not found uniquely: {args.case_id}")
    before = frame.loc[mask].iloc[0].to_dict()
    revised_at = datetime.now(UTC).isoformat()
    recommendation = {"labels": labels, "primary_category": primary}
    frame.loc[mask, "ai_recommendation"] = json.dumps(
        recommendation, ensure_ascii=False, sort_keys=True
    )
    frame.loc[mask, "ai_confidence"] = args.confidence
    frame.loc[mask, "ai_rationale"] = args.rationale
    frame.loc[mask, "evidence_event_ids"] = args.evidence_event_ids
    frame.loc[mask, "ambiguity_flag"] = str(args.potential_ambiguity != "none")
    frame.loc[mask, "potential_ambiguity"] = args.potential_ambiguity
    frame.loc[mask, "codebook_rule_used"] = args.codebook_rule
    frame.loc[mask, "generated_at_utc"] = revised_at
    frame.loc[mask, "assistant_version"] = "researcher-refined-ai-v1"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    audit = {
        "case_id": args.case_id,
        "revised_at_utc": revised_at,
        "previous_suggestion": before,
        "revised_suggestion": recommendation,
        "revised_confidence": args.confidence,
        "revised_rationale": args.rationale,
        "reason": "Deeper evidence analysis superseded lexical triage before human exposure.",
    }
    with (args.output_dir / "ai_suggestion_revision_audit.jsonl").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write(json.dumps(audit, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
