#!/usr/bin/env python3
"""Build final RQ2 human targets and descriptive post-adjudication artifacts.

This script never recomputes or rewrites pre-adjudication agreement. It combines
exact Reviewer-A/B matches with the separately locked human-adjudication ledger.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


LABELS = [
    "specification", "retrieval", "planning", "generation",
    "execution", "repair", "other", "unclear_multi_causal",
]
DISPLAY = {label: label.replace("_", " ").title() for label in LABELS}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def tex_escape(value: str) -> str:
    return (value.replace("\\", r"\textbackslash{}")
                 .replace("_", r"\_")
                 .replace("%", r"\%")
                 .replace("&", r"\&")
                 .replace("#", r"\#"))


def draw_figure(stage_rows: list[dict], resolution_rows: list[dict], out: Path) -> None:
    """Render the same restrained two-panel composition to vector PDF and PNG."""
    width_pt, height_pt = 504.7, 260.6  # 178 x 92 mm
    pdf = canvas.Canvas(str(out / "rq2_human_validation.pdf"), pagesize=(width_pt, height_pt))
    pdf.setTitle("RQ2 human validation")
    ink, muted, teal, grid = "#171717", "#5E6462", "#1F6F5F", "#E4E7E5"
    pdf.setFillColor(ink); pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(28, 238, "RQ2 human validation preserves stage targets and resolution provenance")

    def panel(x: float, y: float, w: float, h: float, title: str, labels: list[str], values: list[int], colors: list[str], denominator: int) -> None:
        pdf.setFillColor(ink); pdf.setFont("Helvetica-Bold", 8.5); pdf.drawString(x, y + h + 13, title)
        label_w = max(stringWidth(label, "Helvetica", 7.5) for label in labels) + 7
        plot_x, plot_w = x + label_w, w - label_w - 25
        max_v = max(values) if values else 1
        row_h = h / max(len(labels), 1)
        for tick in range(0, max_v + 1, max(1, (max_v + 3) // 4)):
            tx = plot_x + plot_w * tick / max_v
            pdf.setStrokeColor(grid); pdf.setLineWidth(0.4); pdf.line(tx, y, tx, y + h)
            pdf.setFillColor(muted); pdf.setFont("Helvetica", 7); pdf.drawCentredString(tx, y - 10, str(tick))
        for i, (label, value, color) in enumerate(zip(labels, values, colors)):
            cy = y + h - (i + 0.5) * row_h
            pdf.setFillColor(ink); pdf.setFont("Helvetica", 7.5); pdf.drawRightString(plot_x - 4, cy - 2.6, label)
            bar_w = plot_w * value / max_v
            pdf.setFillColor(color); pdf.rect(plot_x, cy - row_h * 0.27, bar_w, row_h * 0.54, stroke=0, fill=1)
            pct = 100 * value / denominator
            pdf.setFillColor(ink); pdf.setFont("Helvetica", 7.2); pdf.drawString(plot_x + bar_w + 3, cy - 2.5, f"{value} ({pct:.1f}%)")
        pdf.setFillColor(muted); pdf.setFont("Helvetica", 7.5); pdf.drawCentredString(plot_x + plot_w / 2, y - 23, f"Packets (n={denominator})")

    stage_plot = [row for row in stage_rows if row["count"] > 0]
    panel(28, 48, 268, 156, "(a) Final human stage targets", [DISPLAY[row["stage"]] for row in stage_plot], [row["count"] for row in stage_plot], [teal] * len(stage_plot), 127)
    name = {"reviewer_a": "Matched Reviewer A", "reviewer_b": "Matched Reviewer B", "neither": "Different from both", "both": "Matched both"}
    resolution_plot = [row for row in resolution_rows if row["count"] > 0]
    panel(320, 48, 160, 156, "(b) Adjudication disposition", [name[row["resolution"]] for row in resolution_plot], [row["count"] for row in resolution_plot], [muted, teal, "#B6B6B0"][:len(resolution_plot)], 40)
    pdf.showPage(); pdf.save()

    scale = 3
    img = Image.new("RGB", (round(width_pt * scale), round(height_pt * scale)), "white")
    draw = ImageDraw.Draw(img)
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    bold_path = Path("C:/Windows/Fonts/arialbd.ttf")
    font = lambda size, bold=False: ImageFont.truetype(str(bold_path if bold else font_path), round(size * scale))
    draw.text((28*scale, 12*scale), "RQ2 human validation preserves stage targets and resolution provenance", fill=ink, font=font(10.5, True))
    def png_panel(x, y, w, h, title, labels, values, colors, denominator):
        draw.text((x*scale, (height_pt-y-h-13)*scale), title, fill=ink, font=font(8.5, True))
        label_w = max(draw.textlength(label, font=font(7.5)) / scale for label in labels) + 7
        plot_x, plot_w = x + label_w, w - label_w - 25
        max_v = max(values); row_h = h / len(labels)
        for tick in range(0, max_v + 1, max(1, (max_v + 3)//4)):
            tx = plot_x + plot_w*tick/max_v
            draw.line((tx*scale,(height_pt-y-h)*scale,tx*scale,(height_pt-y)*scale),fill=grid,width=1)
            text=str(tick); tw=draw.textlength(text,font=font(7))/scale
            draw.text(((tx-tw/2)*scale,(height_pt-y+2)*scale),text,fill=muted,font=font(7))
        for i,(label,value,color) in enumerate(zip(labels,values,colors)):
            cy=y+h-(i+0.5)*row_h; tw=draw.textlength(label,font=font(7.5))/scale
            draw.text(((plot_x-4-tw)*scale,(height_pt-cy-3)*scale),label,fill=ink,font=font(7.5))
            bw=plot_w*value/max_v
            draw.rectangle((plot_x*scale,(height_pt-cy-row_h*.27)*scale,(plot_x+bw)*scale,(height_pt-cy+row_h*.27)*scale),fill=color)
            draw.text(((plot_x+bw+3)*scale,(height_pt-cy-3)*scale),f"{value} ({100*value/denominator:.1f}%)",fill=ink,font=font(7.2))
    png_panel(28,48,268,156,"(a) Final human stage targets",[DISPLAY[r["stage"]] for r in stage_plot],[r["count"] for r in stage_plot],[teal]*len(stage_plot),127)
    png_panel(320,48,160,156,"(b) Adjudication disposition",[name[r["resolution"]] for r in resolution_plot],[r["count"] for r in resolution_plot],[muted,teal,"#B6B6B0"][:len(resolution_plot)],40)
    img.save(out / "rq2_human_validation.png", dpi=(300,300))


def build(a_path: Path, b_path: Path, adjudication_path: Path, agreement_path: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    a_rows = load_jsonl(a_path)
    b_rows = load_jsonl(b_path)
    adjudication_rows = load_jsonl(adjudication_path)
    agreement = json.loads(agreement_path.read_text(encoding="utf-8"))

    a = {row["packet_id"]: row for row in a_rows}
    b = {row["packet_id"]: row for row in b_rows}
    adjudication = {row["packet_id"]: row for row in adjudication_rows}
    if len(a) != 127 or len(b) != 127 or set(a) != set(b):
        raise ValueError("Reviewer ledgers must contain the same 127 unique packets")
    disagreements = {packet_id for packet_id in a if a[packet_id]["primary_stage"] != b[packet_id]["primary_stage"]}
    if len(disagreements) != 40 or set(adjudication) != disagreements:
        raise ValueError("Adjudication ledger must cover exactly the 40 pre-adjudication disagreements")
    if agreement["disagreement_count"] != 40 or agreement["adjudication_performed"] is not False:
        raise ValueError("Pre-adjudication agreement artifact was not preserved")

    final_rows = []
    for packet_id in sorted(a):
        ar, br = a[packet_id], b[packet_id]
        if packet_id in adjudication:
            jr = adjudication[packet_id]
            final_stage = jr["adjudicated_label"]
            source = "human_adjudication"
            adjudication_confidence = jr["confidence"].lower()
            adjudication_rationale = jr["rationale"]
            adjudicated_at = jr["adjudicated_at_utc"]
        else:
            if ar["primary_stage"] != br["primary_stage"]:
                raise AssertionError(packet_id)
            final_stage = ar["primary_stage"]
            source = "reviewer_exact_match"
            adjudication_confidence = None
            adjudication_rationale = None
            adjudicated_at = None
        final_rows.append({
            "schema_version": "rq2-final-human-stage-target-v1",
            "packet_id": packet_id,
            "final_stage": final_stage,
            "resolution_source": source,
            "reviewer_a_stage": ar["primary_stage"],
            "reviewer_b_stage": br["primary_stage"],
            "reviewer_a_confidence": ar["confidence"].lower(),
            "reviewer_b_confidence": br["confidence"].lower(),
            "reviewer_a_evidence_event_ids": ar["evidence_event_ids"],
            "reviewer_b_evidence_event_ids": br["evidence_event_ids"],
            "adjudication_confidence": adjudication_confidence,
            "adjudication_rationale": adjudication_rationale,
            "adjudicated_at_utc": adjudicated_at,
            "pre_adjudication_agreement": source == "reviewer_exact_match",
        })

    write_jsonl(out / "final_stage_targets.jsonl", final_rows)
    stage_counts = Counter(row["final_stage"] for row in final_rows)
    stage_rows = [{"stage": label, "count": stage_counts[label], "percent": round(100 * stage_counts[label] / 127, 1)} for label in LABELS]
    write_csv(out / "final_stage_distribution.csv", ["stage", "count", "percent"], stage_rows)

    confidence_rows = []
    for role, rows, field in [
        ("Reviewer A", a_rows, "confidence"), ("Reviewer B", b_rows, "confidence"),
        ("Adjudicator", adjudication_rows, "confidence")
    ]:
        counts = Counter(str(row[field]).lower() for row in rows)
        for level in ["high", "medium", "low"]:
            confidence_rows.append({"source": role, "confidence": level, "count": counts[level], "denominator": len(rows), "percent": round(100 * counts[level] / len(rows), 1)})
    write_csv(out / "confidence_distribution.csv", ["source", "confidence", "count", "denominator", "percent"], confidence_rows)

    resolution_counts = Counter()
    transition_counts = Counter()
    for packet_id, jr in adjudication.items():
        a_label, b_label, final = a[packet_id]["primary_stage"], b[packet_id]["primary_stage"], jr["adjudicated_label"]
        if final == a_label and final == b_label:
            disposition = "both"
        elif final == a_label:
            disposition = "reviewer_a"
        elif final == b_label:
            disposition = "reviewer_b"
        else:
            disposition = "neither"
        resolution_counts[disposition] += 1
        transition_counts[(a_label, b_label, final)] += 1
    resolution_rows = [{"resolution": key, "count": resolution_counts[key], "percent_of_disagreements": round(100 * resolution_counts[key] / 40, 1)} for key in ["reviewer_a", "reviewer_b", "neither", "both"]]
    write_csv(out / "disagreement_resolution_distribution.csv", ["resolution", "count", "percent_of_disagreements"], resolution_rows)
    boundary_rows = [{"reviewer_a_stage": key[0], "reviewer_b_stage": key[1], "adjudicated_stage": key[2], "count": value} for key, value in sorted(transition_counts.items())]
    write_csv(out / "boundary_resolution_crosswalk.csv", ["reviewer_a_stage", "reviewer_b_stage", "adjudicated_stage", "count"], boundary_rows)

    provenance = {
        "schema_version": "rq2-final-human-provenance-v1",
        "status": "PASS",
        "packet_count": 127,
        "exact_match_targets": 87,
        "human_adjudicated_targets": 40,
        "pre_adjudication_agreement_immutable": True,
        "adjudicated_consensus_is_inter_rater_agreement": False,
        "source_hashes": {
            "reviewer_a": sha256(a_path), "reviewer_b": sha256(b_path),
            "adjudication_ledger": sha256(adjudication_path), "pre_adjudication_agreement": sha256(agreement_path),
        },
        "output_hashes": {"final_stage_targets": sha256(out / "final_stage_targets.jsonl")},
    }
    write_json(out / "provenance.json", provenance)

    table_tex = [
        r"\begin{table}[t]", r"\centering", r"\caption{Final human-validated RQ2 stage targets.}",
        r"\label{tab:rq2-final-stage-distribution}", r"\begin{tabular}{lrr}", r"\toprule",
        r"Stage & Count & Share (\%) \\", r"\midrule",
    ]
    table_tex += [f"{tex_escape(DISPLAY[row['stage']])} & {row['count']} & {row['percent']:.1f} \\\\" for row in stage_rows]
    table_tex += [r"\bottomrule", r"\end{tabular}", r"\begin{minipage}{0.94\linewidth}\footnotesize",
                  r"Targets combine 87 exact reviewer matches with 40 separately locked human adjudications. Pre-adjudication agreement remains 87/127 (68.5\%); adjudicated consensus is not an inter-rater agreement estimate.",
                  r"\end{minipage}", r"\end{table}"]
    (out / "rq2_final_stage_distribution.tex").write_text("\n".join(table_tex) + "\n", encoding="utf-8")

    resolution_tex = [
        r"\begin{table}[t]", r"\centering", r"\caption{Disposition of the 40 RQ2 disagreements after human adjudication.}",
        r"\label{tab:rq2-adjudication-resolution}", r"\begin{tabular}{lrr}", r"\toprule",
        r"Final decision relation & Count & Share (\%) \\", r"\midrule",
    ]
    labels = {"reviewer_a": "Matched Reviewer A", "reviewer_b": "Matched Reviewer B", "neither": "Different from both", "both": "Matched both"}
    resolution_tex += [f"{labels[row['resolution']]} & {row['count']} & {row['percent_of_disagreements']:.1f} \\\\" for row in resolution_rows]
    resolution_tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "rq2_adjudication_resolution.tex").write_text("\n".join(resolution_tex) + "\n", encoding="utf-8")

    report = [
        "# RQ2 final human-target audit", "", "- Status: **PASS**", "- Final targets: **127/127**",
        "- Exact Reviewer-A/B matches: **87**", "- Human-adjudicated disagreements: **40/40**",
        "- Reviewer ledgers modified: **no**", "- Pre-adjudication statistics overwritten: **no**", "",
        "## Interpretation boundary", "",
        "The final target ledger is suitable for downstream descriptive and predictive analyses. It is not a new estimate of inter-rater agreement. The immutable pre-adjudication agreement remains 87/127 (68.5%, Wilson 95% CI 60.0%-75.9%), with Cohen's kappa 0.599 (bootstrap 95% CI 0.504-0.691).", "",
        "## Adjudication disposition", "",
    ]
    report += [f"- {labels[row['resolution']]}: {row['count']}/40 ({row['percent_of_disagreements']:.1f}%)" for row in resolution_rows]
    (out / "RQ2_FINAL_HUMAN_TARGET_AUDIT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    fragment = (
        "The two reviewers agreed on 87 of 127 packets (68.5%; Wilson 95% CI 60.0--75.9%), "
        "with Cohen's $\\kappa=0.599$ (bootstrap 95% CI 0.504--0.691). A human adjudicator "
        "resolved all 40 disagreements under the frozen codebook. We use the resulting 127 "
        "human-validated targets for downstream RQ2 analyses, while retaining the pre-adjudication "
        "statistics as the sole inter-rater agreement estimates.\n"
    )
    (out / "rq2_human_results_fragment.tex").write_text(fragment, encoding="utf-8")

    spec = {
        "claim": "Final RQ2 targets preserve both stage prevalence and the provenance of disagreement resolution.",
        "visual_form": "two-panel horizontal bar chart",
        "metric": "packet count", "unit": "packets", "direction": "descriptive",
        "focal_series": ["final human stage targets", "human adjudication disposition"],
        "target_width_mm": 178, "target_height_mm": 92,
        "uncertainty": "not applicable; complete census of 127 packets and 40 disagreements",
        "output_formats": ["pdf", "png"],
    }
    write_json(out / "rq2_human_figure_visual_spec.json", spec)

    draw_figure(stage_rows, resolution_rows, out)

    provenance["output_hashes"].update({
        "final_stage_distribution": sha256(out / "final_stage_distribution.csv"),
        "boundary_resolution_crosswalk": sha256(out / "boundary_resolution_crosswalk.csv"),
        "vector_figure": sha256(out / "rq2_human_validation.pdf"),
    })
    write_json(out / "provenance.json", provenance)
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewer-a", type=Path, default=Path("artifacts/private/rq2_stage_annotation/reviewer_a_locked_labels.jsonl"))
    parser.add_argument("--reviewer-b", type=Path, default=Path("artifacts/private/rq2_stage_annotation/reviewer_b_locked_labels.jsonl"))
    parser.add_argument("--adjudication", type=Path, default=Path("artifacts/private/rq2_stage_annotations/adjudication_ledger.jsonl"))
    parser.add_argument("--agreement", type=Path, default=Path("artifacts/analysis/rq2_stage_agreement/agreement_report.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/analysis/rq2_stage_final"))
    args = parser.parse_args()
    print(json.dumps(build(args.reviewer_a, args.reviewer_b, args.adjudication, args.agreement, args.out), indent=2))


if __name__ == "__main__":
    main()
