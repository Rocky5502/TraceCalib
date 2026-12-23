"""Validate RQ2 agreement calculations and publication artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from pypdf import PdfReader

LABELS = {
    "specification",
    "retrieval",
    "planning",
    "generation",
    "execution",
    "repair",
    "other",
    "unclear_multi_causal",
}


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agreement-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = read_json(args.agreement_dir / "agreement_report.json")
    if report["status"] != "PASS_COMPLETE_PRE_ADJUDICATION_AGREEMENT":
        raise ValueError("agreement report is not complete")
    if report["packet_count"] != 127:
        raise ValueError("agreement packet census drift")
    if report["primary_exact_agreement_count"] + report["disagreement_count"] != 127:
        raise ValueError("agreement accounting does not reconcile")

    matrix_rows = read_csv(args.agreement_dir / "primary_disagreement_matrix.csv")
    if len(matrix_rows) != 64:
        raise ValueError("confusion matrix must contain 8x8 cells")
    if sum(int(row["count"]) for row in matrix_rows) != 127:
        raise ValueError("confusion matrix total does not reconcile")
    diagonal = sum(
        int(row["count"])
        for row in matrix_rows
        if row["reviewer_a_primary"] == row["reviewer_b_primary"]
    )
    if diagonal != report["primary_exact_agreement_count"]:
        raise ValueError("confusion matrix diagonal does not match exact agreement")
    if {row["reviewer_a_primary"] for row in matrix_rows} != LABELS:
        raise ValueError("Reviewer-A confusion labels are incomplete")
    if {row["reviewer_b_primary"] for row in matrix_rows} != LABELS:
        raise ValueError("Reviewer-B confusion labels are incomplete")

    categories = read_csv(args.agreement_dir / "per_category_agreement.csv")
    if {row["category"] for row in categories} != LABELS:
        raise ValueError("per-category agreement labels are incomplete")
    queue = [
        json.loads(line)
        for line in (args.agreement_dir / "adjudication_queue.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    if len(queue) != report["disagreement_count"]:
        raise ValueError("adjudication queue does not match disagreement count")
    if any(
        row["adjudicated_primary"]
        or row["adjudicated_secondary"]
        or row["adjudication_rationale"]
        or row["adjudicator_id"]
        or row["adjudicated_at_utc"]
        or row["label_locked"] is not False
        for row in queue
    ):
        raise ValueError("adjudication queue contains an unauthorized decision")

    visual_checks: dict[str, object] = {}
    for stem in ("rq2_reviewer_agreement_heatmap", "rq2_reviewer_label_distribution"):
        svg = args.figures_dir / f"{stem}.svg"
        pdf = args.figures_dir / f"{stem}.pdf"
        ET.parse(svg)
        reader = PdfReader(pdf)
        if len(reader.pages) != 1:
            raise ValueError(f"{pdf} must contain one page")
        visual_checks[stem] = {
            "svg_xml": "PASS",
            "pdf_pages": 1,
            "pdf_width_points": float(reader.pages[0].mediabox.width),
            "pdf_height_points": float(reader.pages[0].mediabox.height),
        }

    tex_paths = [
        args.agreement_dir / "rq2_agreement_summary.tex",
        args.agreement_dir / "rq2_per_category_agreement.tex",
    ]
    for path in tex_paths:
        content = path.read_text(encoding="utf-8")
        if "\\XX" in content or "\\TODO" in content:
            raise ValueError(f"publication table contains a placeholder: {path}")

    validation = {
        "schema_version": "rq2-agreement-publication-validation-v1",
        "status": "PASS",
        "packet_count": 127,
        "exact_agreement_count": diagonal,
        "disagreement_count": len(queue),
        "matrix_cell_count": len(matrix_rows),
        "matrix_total": 127,
        "category_count": len(categories),
        "adjudication_fields_blank": True,
        "visual_checks": visual_checks,
        "latex_placeholders_absent": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
