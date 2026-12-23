"""Render a compact, recommendation-free human adjudication batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(packet_path: Path, output: Path, start: int, size: int) -> None:
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    if packet.get("recommendation_included") or packet.get("test_partition_accessed"):
        raise ValueError("Adjudication packet violates governance")
    cases = list(packet.get("cases", []))
    selected = [row for row in cases if start <= int(row["review_order"]) < start + size]
    if not selected:
        raise ValueError("Requested adjudication batch is empty")
    lines = [
        f"# RQ2 adjudication batch {start:02d}–{start + len(selected) - 1:02d}",
        "",
        "Human adjudication required. Reviewer labels are immutable; no automated adjudication "
        "recommendation is included.",
        "",
    ]
    for row in selected:
        lines.extend(
            [
                f"## {row['review_order']:02d}. {row['packet_id']}",
                "",
                f"- Reviewer A: `{row['reviewer_a_label']}`",
                f"- Reviewer B: `{row['reviewer_b_label']}`",
                f"- Neutral summary: {row['neutral_problem_summary']}",
                "- A evidence: " + ", ".join(row["reviewer_a_evidence_ids"]),
                "- B evidence: " + ", ".join(row["reviewer_b_evidence_ids"]),
                f"- Evidence digest: {row['neutral_evidence_comparison']}",
                "- Human decision: `[label]; [HIGH/MEDIUM/LOW]; [concise rationale]`",
                "",
            ]
        )
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--size", type=int, default=5)
    args = parser.parse_args()
    render(args.packet, args.out, args.start, args.size)


if __name__ == "__main__":
    main()
