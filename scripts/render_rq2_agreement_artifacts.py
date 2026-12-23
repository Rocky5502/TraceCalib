# ruff: noqa: E501
"""Render publication artifacts from completed immutable RQ2 reviewer labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from reportlab.lib.colors import Color, HexColor
from reportlab.pdfgen import canvas

LABELS = (
    "specification",
    "retrieval",
    "planning",
    "generation",
    "execution",
    "repair",
    "other",
    "unclear_multi_causal",
)
DISPLAY = {
    "specification": "Specification",
    "retrieval": "Retrieval",
    "planning": "Planning",
    "generation": "Generation",
    "execution": "Execution",
    "repair": "Repair",
    "other": "Other",
    "unclear_multi_causal": "Unclear / multi-causal",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value: float | None, digits: int = 1) -> str:
    return "NA" if value is None else f"{100 * value:.{digits}f}%"


def pct_latex(value: float | None, digits: int = 1) -> str:
    return "NA" if value is None else f"{100 * value:.{digits}f}\\%"


def number(value: float | None, digits: int = 3) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def latex_escape(value: str) -> str:
    return (
        value.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def shade(value: int, maximum: int) -> tuple[str, str]:
    intensity = 0 if maximum == 0 else value / maximum
    low = (247, 251, 255)
    high = (8, 81, 156)
    rgb = tuple(round(low[i] + intensity * (high[i] - low[i])) for i in range(3))
    fill = "#" + "".join(f"{channel:02x}" for channel in rgb)
    text = "#ffffff" if intensity > 0.48 else "#172033"
    return fill, text


def heatmap_svg(path: Path, matrix: dict[tuple[str, str], int], n: int) -> None:
    width, height = 820, 690
    left, top, cell = 190, 110, 58
    maximum = max(matrix.values())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#172033}.title{font-size:20px;font-weight:700}.axis{font-size:14px;font-weight:700}.tick{font-size:12px}.count{font-size:13px;font-weight:700}</style>",
        '<text class="title" x="410" y="30" text-anchor="middle">Pre-adjudication primary-stage agreement</text>',
        f'<text class="tick" x="410" y="52" text-anchor="middle">n={n}; rows: Reviewer A; columns: Reviewer B</text>',
        f'<text class="axis" x="{left + 4 * cell}" y="76" text-anchor="middle">Reviewer B label</text>',
        f'<text class="axis" x="30" y="{top + 4 * cell}" text-anchor="middle" transform="rotate(-90 30 {top + 4 * cell})">Reviewer A label</text>',
    ]
    for index, label in enumerate(LABELS):
        x = left + index * cell + cell / 2
        y = top - 8
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{y}" text-anchor="end" transform="rotate(-45 {x:.1f} {y})">{html.escape(DISPLAY[label])}</text>'
        )
        parts.append(
            f'<text class="tick" x="{left - 10}" y="{top + index * cell + cell / 2 + 4:.1f}" text-anchor="end">{html.escape(DISPLAY[label])}</text>'
        )
    for row, left_label in enumerate(LABELS):
        for column, right_label in enumerate(LABELS):
            value = matrix[(left_label, right_label)]
            fill, text_color = shade(value, maximum)
            x, y = left + column * cell, top + row * cell
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#cbd5e1" stroke-width="1"/>'
            )
            parts.append(
                f'<text class="count" x="{x + cell / 2}" y="{y + cell / 2 + 5}" text-anchor="middle" style="fill:{text_color}">{value}</text>'
            )
    parts.append(
        '<text class="tick" x="190" y="620">Counts are shown in every cell; zeroes represent observed empty combinations.</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def heatmap_pdf(path: Path, matrix: dict[tuple[str, str], int], n: int) -> None:
    width, height = 8.2 * 72, 6.9 * 72
    left, top, cell = 138, height - 104, 39
    maximum = max(matrix.values())
    pdf = canvas.Canvas(str(path), pagesize=(width, height))
    pdf.setTitle("Pre-adjudication primary-stage agreement")
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawCentredString(width / 2, height - 22, "Pre-adjudication primary-stage agreement")
    pdf.setFont("Helvetica", 8)
    pdf.drawCentredString(width / 2, height - 37, f"n={n}; rows: Reviewer A; columns: Reviewer B")
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawCentredString(left + 4 * cell, height - 55, "Reviewer B label")
    pdf.saveState()
    pdf.translate(24, top - 4 * cell)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, "Reviewer A label")
    pdf.restoreState()
    pdf.setFont("Helvetica", 6.5)
    for index, label in enumerate(LABELS):
        pdf.saveState()
        pdf.translate(left + index * cell + cell / 2, top + 5)
        pdf.rotate(45)
        pdf.drawString(0, 0, DISPLAY[label])
        pdf.restoreState()
        pdf.drawRightString(left - 7, top - index * cell - cell / 2 - 2, DISPLAY[label])
    for row, left_label in enumerate(LABELS):
        for column, right_label in enumerate(LABELS):
            value = matrix[(left_label, right_label)]
            fill, text_color = shade(value, maximum)
            x, y = left + column * cell, top - (row + 1) * cell
            pdf.setFillColor(HexColor(fill))
            pdf.setStrokeColor(HexColor("#cbd5e1"))
            pdf.rect(x, y, cell, cell, fill=1, stroke=1)
            pdf.setFillColor(HexColor(text_color))
            pdf.setFont("Helvetica-Bold", 8)
            pdf.drawCentredString(x + cell / 2, y + cell / 2 - 3, str(value))
    pdf.setFillColor(HexColor("#172033"))
    pdf.setFont("Helvetica", 7)
    pdf.drawString(left, 33, "Counts appear in every cell; zeroes are observed empty combinations.")
    pdf.showPage()
    pdf.save()


def distribution_svg(path: Path, counts_a: Counter[str], counts_b: Counter[str], n: int) -> None:
    width, height = 820, 560
    left, top, chart_width, row_height = 190, 80, 540, 52
    maximum = max(max(counts_a.values()), max(counts_b.values()))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#172033}.title{font-size:20px;font-weight:700}.tick{font-size:12px}.value{font-size:11px;font-weight:700}</style>",
        '<text class="title" x="410" y="30" text-anchor="middle">Primary-stage label distributions</text>',
        f'<text class="tick" x="410" y="50" text-anchor="middle">n={n} packets per reviewer</text>',
        '<rect x="550" y="18" width="18" height="10" fill="#173f6b"/><text class="tick" x="574" y="27">Reviewer A</text>',
        '<rect x="665" y="18" width="18" height="10" fill="#ffffff" stroke="#173f6b" stroke-width="2"/><text class="tick" x="689" y="27">Reviewer B</text>',
    ]
    for tick in range(0, maximum + 1, 10):
        x = left + chart_width * tick / maximum
        parts.append(
            f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" y2="{top + len(LABELS) * row_height}" stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{top - 20}" text-anchor="middle">{tick}</text>'
        )
    for index, label in enumerate(LABELS):
        y = top + index * row_height
        parts.append(
            f'<text class="tick" x="{left - 12}" y="{y + 21}" text-anchor="end">{html.escape(DISPLAY[label])}</text>'
        )
        a_width = chart_width * counts_a[label] / maximum
        b_width = chart_width * counts_b[label] / maximum
        parts.append(
            f'<rect x="{left}" y="{y + 4}" width="{a_width:.1f}" height="16" fill="#173f6b"/>'
        )
        parts.append(
            f'<rect x="{left}" y="{y + 25}" width="{b_width:.1f}" height="16" fill="#ffffff" stroke="#173f6b" stroke-width="2"/>'
        )
        parts.append(
            f'<text class="value" x="{left + a_width + 6:.1f}" y="{y + 16}">{counts_a[label]}</text>'
        )
        parts.append(
            f'<text class="value" x="{left + b_width + 6:.1f}" y="{y + 38}">{counts_b[label]}</text>'
        )
    parts.append('<text class="tick" x="460" y="535" text-anchor="middle">Packet count</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def distribution_pdf(path: Path, counts_a: Counter[str], counts_b: Counter[str], n: int) -> None:
    width, height = 8.2 * 72, 5.6 * 72
    left, top, chart_width, row_height = 142, height - 67, 360, 34
    maximum = max(max(counts_a.values()), max(counts_b.values()))
    pdf = canvas.Canvas(str(path), pagesize=(width, height))
    pdf.setTitle("Primary-stage label distributions")
    pdf.setFillColor(HexColor("#172033"))
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawCentredString(width / 2, height - 22, "Primary-stage label distributions")
    pdf.setFont("Helvetica", 8)
    pdf.drawCentredString(width / 2, height - 36, f"n={n} packets per reviewer")
    pdf.setFillColor(HexColor("#173f6b"))
    pdf.rect(width - 171, height - 25, 12, 7, fill=1, stroke=0)
    pdf.setFillColor(HexColor("#172033"))
    pdf.drawString(width - 155, height - 25, "Reviewer A")
    pdf.setFillColor(Color(1, 1, 1))
    pdf.setStrokeColor(HexColor("#173f6b"))
    pdf.rect(width - 92, height - 25, 12, 7, fill=1, stroke=1)
    pdf.setFillColor(HexColor("#172033"))
    pdf.drawString(width - 76, height - 25, "Reviewer B")
    for tick in range(0, maximum + 1, 10):
        x = left + chart_width * tick / maximum
        pdf.setStrokeColor(HexColor("#e2e8f0"))
        pdf.line(x, top + 5, x, top - len(LABELS) * row_height)
        pdf.setFillColor(HexColor("#172033"))
        pdf.setFont("Helvetica", 7)
        pdf.drawCentredString(x, top + 10, str(tick))
    for index, label in enumerate(LABELS):
        y = top - index * row_height
        pdf.setFillColor(HexColor("#172033"))
        pdf.setFont("Helvetica", 7)
        pdf.drawRightString(left - 7, y - 11, DISPLAY[label])
        a_width = chart_width * counts_a[label] / maximum
        b_width = chart_width * counts_b[label] / maximum
        pdf.setFillColor(HexColor("#173f6b"))
        pdf.setStrokeColor(HexColor("#173f6b"))
        pdf.rect(left, y - 8, a_width, 10, fill=1, stroke=0)
        pdf.setFillColor(Color(1, 1, 1))
        pdf.rect(left, y - 22, b_width, 10, fill=1, stroke=1)
        pdf.setFillColor(HexColor("#172033"))
        pdf.setFont("Helvetica-Bold", 7)
        pdf.drawString(left + a_width + 4, y - 6, str(counts_a[label]))
        pdf.drawString(left + b_width + 4, y - 20, str(counts_b[label]))
    pdf.setFont("Helvetica", 8)
    pdf.drawCentredString(left + chart_width / 2, 20, "Packet count")
    pdf.showPage()
    pdf.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agreement-dir", type=Path, required=True)
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()

    report = read_json(args.agreement_dir / "agreement_report.json")
    provenance = read_json(args.agreement_dir / "provenance.json")
    category_rows = read_csv(args.agreement_dir / "per_category_agreement.csv")
    matrix_rows = read_csv(args.agreement_dir / "primary_disagreement_matrix.csv")
    confidence_rows = read_csv(args.agreement_dir / "confidence_stratified_agreement.csv")
    reviewer_a = read_jsonl(args.reviewer_a)
    reviewer_b = read_jsonl(args.reviewer_b)
    indexed_a = {row["packet_id"]: row for row in reviewer_a}
    indexed_b = {row["packet_id"]: row for row in reviewer_b}
    if len(indexed_a) != 127 or set(indexed_a) != set(indexed_b):
        raise ValueError("publication rendering requires 127 matching immutable packets")

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    matrix = {
        (row["reviewer_a_primary"], row["reviewer_b_primary"]): int(row["count"])
        for row in matrix_rows
    }
    counts_a = Counter(str(row["primary_stage"]) for row in reviewer_a)
    counts_b = Counter(str(row["primary_stage"]) for row in reviewer_b)

    summary_rows = [
        {
            "metric": "Primary exact agreement",
            "estimate": report["primary_raw_agreement"],
            "lower_95": report["primary_raw_agreement_wilson_95_ci"][0],
            "upper_95": report["primary_raw_agreement_wilson_95_ci"][1],
            "n": report["packet_count"],
            "method": "Wilson interval",
        },
        {
            "metric": "Cohen kappa",
            "estimate": report["primary_cohen_kappa"],
            "lower_95": report["primary_cohen_kappa_bootstrap_95_ci"][0],
            "upper_95": report["primary_cohen_kappa_bootstrap_95_ci"][1],
            "n": report["packet_count"],
            "method": "10,000 packet bootstrap replicates",
        },
        {
            "metric": "Confidence-weighted exact agreement",
            "estimate": report["confidence_analysis"]["confidence_weighted_raw_agreement"],
            "lower_95": "",
            "upper_95": "",
            "n": report["packet_count"],
            "method": "Descriptive sensitivity; minimum joint ordinal confidence weight",
        },
    ]
    write_csv(args.agreement_dir / "RQ2_AGREEMENT_TABLE.csv", summary_rows)
    confusion_rows = []
    for left in LABELS:
        row: dict[str, Any] = {"reviewer_a_primary": left}
        row.update({right: matrix[(left, right)] for right in LABELS})
        confusion_rows.append(row)
    write_csv(args.agreement_dir / "RQ2_CONFUSION_MATRIX.csv", confusion_rows)
    write_csv(args.agreement_dir / "RQ2_CONFIDENCE_ANALYSIS.csv", confidence_rows)
    unclear_rows = report["unclear_multi_causal_analysis"]["crosswalk_rows"]
    write_csv(args.agreement_dir / "RQ2_UNCLEAR_MULTI_CAUSAL_ANALYSIS.csv", unclear_rows)

    top_pairs = Counter(
        (indexed_a[packet]["primary_stage"], indexed_b[packet]["primary_stage"])
        for packet in indexed_a
        if indexed_a[packet]["primary_stage"] != indexed_b[packet]["primary_stage"]
    )
    pair_lines = "\n".join(
        f"- `{left}` vs `{right}`: {count} {'packet' if count == 1 else 'packets'}"
        for (left, right), count in top_pairs.most_common()
    )
    kappa_md = f"""# RQ2 pre-adjudication agreement analysis

Status: **PASS — complete independent comparison**

- Packets: {report["packet_count"]}
- Exact primary agreement: {report["primary_exact_agreement_count"]}/{report["packet_count"]} ({pct(report["primary_raw_agreement"])}; Wilson 95% CI {pct(report["primary_raw_agreement_wilson_95_ci"][0])}–{pct(report["primary_raw_agreement_wilson_95_ci"][1])})
- Cohen's kappa: {number(report["primary_cohen_kappa"])} (packet-bootstrap 95% CI {number(report["primary_cohen_kappa_bootstrap_95_ci"][0])}–{number(report["primary_cohen_kappa_bootstrap_95_ci"][1])}; 10,000 replicates, seed 20260825)
- Disagreements: {report["disagreement_count"]}/{report["packet_count"]} ({pct(report["disagreement_count"] / report["packet_count"])})
- Confidence-weighted exact agreement: {pct(report["confidence_analysis"]["confidence_weighted_raw_agreement"])}. This is a descriptive sensitivity analysis using the minimum of the reviewers' ordinal weights (low=1, medium=2, high=3), not an inferential estimator.

Reviewer A is an AI-assisted human-review arm. Reviewer B is a separate recommendation-blind independent human reviewer. These statistics are therefore reported as assisted-human versus independent-human agreement, not as two unaided independent annotations.

## Unclear/multi-causal boundary

Reviewer A used `unclear_multi_causal` for {report["unclear_multi_causal_analysis"]["reviewer_a_count"]} packets; Reviewer B used it for {report["unclear_multi_causal_analysis"]["reviewer_b_count"]}. Of Reviewer A's unclear packets, Reviewer B assigned `other` to 9 and `retrieval` to 3. This asymmetry is a codebook-boundary finding for human adjudication; it must not be silently recoded to increase agreement.

## Most frequent disagreement pairs

{pair_lines}

No adjudication has been performed. Both original label ledgers remain immutable.
"""
    (args.reports_dir / "COHEN_KAPPA_ANALYSIS.md").write_text(kappa_md, encoding="utf-8")

    disagreements = [
        packet
        for packet in sorted(indexed_a)
        if indexed_a[packet]["primary_stage"] != indexed_b[packet]["primary_stage"]
    ]
    case_lines = [
        "# RQ2 disagreement case study",
        "",
        f"The pre-adjudication comparison contains {len(disagreements)} primary-label disagreements.",
        "The most frequent disagreement pairs are listed below; no case is adjudicated here.",
        "",
        *pair_lines.splitlines(),
        "",
        "The strong fallback-category asymmetry (`unclear_multi_causal` for Reviewer A and `other` for Reviewer B) should be reviewed first because it may reflect a codebook interpretation boundary rather than a substantive stage disagreement.",
    ]
    (args.reports_dir / "RQ2_DISAGREEMENT_CASE_STUDY.md").write_text(
        "\n".join(case_lines) + "\n", encoding="utf-8"
    )
    queue_lines = [
        "# RQ2 human adjudication queue",
        "",
        "Status: **OPEN — human adjudication required**",
        "",
        "Both initial labels are immutable. The official adjudicated label remains blank until a human adjudicator explicitly approves or edits a decision.",
        "",
        "| Packet | Reviewer A | Reviewer B | A evidence | B evidence | Adjudicated label |",
        "|---|---|---|---:|---:|---|",
    ]
    for packet in disagreements:
        queue_lines.append(
            f"| {packet} | {indexed_a[packet]['primary_stage']} | {indexed_b[packet]['primary_stage']} | {len(indexed_a[packet]['evidence_event_ids'])} | {len(indexed_b[packet]['evidence_event_ids'])} |  |"
        )
    queue_lines.extend(
        [
            "",
            "The machine-readable queue preserves both reviewers' supporting evidence-event IDs and blank adjudication fields in `artifacts/analysis/rq2_stage_agreement/adjudication_queue.jsonl`.",
        ]
    )
    (args.reports_dir / "RQ2_ADJUDICATION_QUEUE.md").write_text(
        "\n".join(queue_lines) + "\n", encoding="utf-8"
    )

    raw_ci = report["primary_raw_agreement_wilson_95_ci"]
    kappa_ci = report["primary_cohen_kappa_bootstrap_95_ci"]
    summary_tex = f"""% Generated from immutable pre-adjudication Reviewer-A/B labels.
\\begin{{table}}[t]
\\caption{{Pre-adjudication RQ2 primary-stage agreement. Reviewer A used AI-assisted human review; Reviewer B was recommendation-blind and independent. Confidence weighting is a descriptive sensitivity analysis using the minimum joint ordinal confidence weight.}}
\\label{{tab:rq2-reviewer-agreement}}
\\small
\\begin{{tabular}}{{lcc}}
\\toprule
Metric & Estimate & 95\\% CI \\\\
\\midrule
Exact agreement & {pct_latex(report["primary_raw_agreement"])} & {pct_latex(raw_ci[0])}--{pct_latex(raw_ci[1])} \\\\
Cohen's $\\kappa$ & {number(report["primary_cohen_kappa"])} & {number(kappa_ci[0])}--{number(kappa_ci[1])} \\\\
Confidence-weighted agreement$^\dagger$ & {pct_latex(report["confidence_analysis"]["confidence_weighted_raw_agreement"])} & --- \\\\
Disagreements & {report["disagreement_count"]}/{report["packet_count"]} & --- \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (args.agreement_dir / "rq2_agreement_summary.tex").write_text(summary_tex, encoding="utf-8")
    category_tex_rows = []
    for row in category_rows:
        estimate = (
            None
            if row["positive_specific_agreement"] in ("", "None")
            else float(row["positive_specific_agreement"])
        )
        kappa = None if row["cohen_kappa"] in ("", "None") else float(row["cohen_kappa"])
        category_tex_rows.append(
            f"{latex_escape(DISPLAY[row['category']])} & {row['reviewer_a_positive_count']} & {row['reviewer_b_positive_count']} & {pct_latex(estimate)} & {number(kappa)} \\\\"
        )
    category_tex = (
        """% Generated from immutable pre-adjudication Reviewer-A/B labels.
\\begin{table*}[t]
\\caption{Per-stage pre-adjudication agreement. Positive agreement avoids dominance by joint negative cases.}
\\label{tab:rq2-reviewer-agreement-by-stage}
\\small
\\begin{tabular}{lrrrr}
\\toprule
Stage & Reviewer A & Reviewer B & Positive agreement & $\\kappa$ \\\\
\\midrule
"""
        + "\n".join(category_tex_rows)
        + """
\\bottomrule
\\end{tabular}
\\end{table*}
"""
    )
    (args.agreement_dir / "rq2_per_category_agreement.tex").write_text(
        category_tex, encoding="utf-8"
    )

    heatmap_svg(args.figures_dir / "rq2_reviewer_agreement_heatmap.svg", matrix, 127)
    heatmap_pdf(args.figures_dir / "rq2_reviewer_agreement_heatmap.pdf", matrix, 127)
    distribution_svg(
        args.figures_dir / "rq2_reviewer_label_distribution.svg", counts_a, counts_b, 127
    )
    distribution_pdf(
        args.figures_dir / "rq2_reviewer_label_distribution.pdf", counts_a, counts_b, 127
    )
    figure_paths = [
        args.figures_dir / "rq2_reviewer_agreement_heatmap.svg",
        args.figures_dir / "rq2_reviewer_agreement_heatmap.pdf",
        args.figures_dir / "rq2_reviewer_label_distribution.svg",
        args.figures_dir / "rq2_reviewer_label_distribution.pdf",
    ]
    figure_provenance = {
        "schema_version": "rq2-agreement-figure-provenance-v1",
        "status": "PASS_PRE_ADJUDICATION",
        "source_provenance": provenance,
        "agreement_report_sha256": sha256(args.agreement_dir / "agreement_report.json"),
        "outputs": {str(path): sha256(path) for path in figure_paths},
        "adjudication_performed": False,
    }
    (args.agreement_dir / "figure_provenance.json").write_text(
        json.dumps(figure_provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"status": "PASS", "figures": len(figure_paths), "disagreements": len(disagreements)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
