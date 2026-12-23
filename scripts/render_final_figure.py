"""Render frozen result-figure contracts to deterministic vector PDFs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
POINTS_PER_INCH = 72


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_contract(figure_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = yaml.safe_load((ROOT / "configs/final_figures.yaml").read_text(encoding="utf-8"))
    if raw.get("status") != "FROZEN_PIPELINE_CONTRACTS_NO_RESULTS":
        raise ValueError("Figure pipeline contracts are not frozen")
    try:
        return raw["figures"][figure_id], raw["style"]
    except KeyError as exc:
        raise ValueError(f"Unknown figure contract: {figure_id}") from exc


def validate_input(frame: pd.DataFrame, contract: dict[str, Any]) -> None:
    missing = [column for column in contract["required_columns"] if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing frozen figure columns: {missing}")
    if frame.empty:
        raise ValueError("Figure input is empty")
    for column in contract["required_columns"]:
        if column not in {"method", "target_model", "access_regime"} and frame[column].isna().any():
            raise ValueError(f"Figure input contains missing values: {column}")


def _scale(value: float, low: float, high: float, start: float, extent: float) -> float:
    if high <= low:
        raise ValueError("Figure axis has no numeric range")
    return start + (value - low) / (high - low) * extent


def _axes(pdf: canvas.Canvas, x: float, y: float, width: float, height: float, title: str) -> None:
    pdf.setStrokeColor("#202124")
    pdf.setLineWidth(0.8)
    pdf.line(x, y, x, y + height)
    pdf.line(x, y, x + width, y)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(x, y + height + 12, title)


def _line_figure(
    pdf: canvas.Canvas,
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    title: str,
    palette: list[str],
    x_label: str,
    y_label: str,
    ideal_reference: bool = False,
) -> None:
    left, bottom, width, height = 58.0, 46.0, 360.0, 225.0
    _axes(pdf, left, bottom, width, height, title)
    pdf.setStrokeColor("#777777")
    pdf.setDash(2, 2)
    for tick in (0.25, 0.5, 0.75):
        y = bottom + tick * height
        pdf.line(left, y, left + width, y)
    pdf.setDash()
    if ideal_reference:
        pdf.setStrokeColor("#555555")
        pdf.setDash(4, 3)
        pdf.line(left, bottom, left + width, bottom + height)
        pdf.setDash()
    pdf.setFont("Helvetica", 7)
    pdf.setFillColor("#202124")
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = left + tick * width
        y = bottom + tick * height
        pdf.drawCentredString(x, bottom - 12, f"{tick:.2f}")
        pdf.drawRightString(left - 5, y - 2, f"{tick:.2f}")
    for index, (method, group) in enumerate(frame.groupby("method", sort=True)):
        rows = group.sort_values(x_column)
        color = palette[index % len(palette)]
        points = [
            (
                _scale(float(row[x_column]), 0.0, 1.0, left, width),
                _scale(float(row[y_column]), 0.0, 1.0, bottom, height),
                float(row["ci_low"]),
                float(row["ci_high"]),
            )
            for _, row in rows.iterrows()
        ]
        pdf.setStrokeColor(color)
        pdf.setFillColor(color)
        pdf.setLineWidth(1.25)
        for first, second in zip(points, points[1:], strict=False):
            pdf.line(first[0], first[1], second[0], second[1])
        for x, y, ci_low, ci_high in points:
            y_low = _scale(ci_low, 0.0, 1.0, bottom, height)
            y_high = _scale(ci_high, 0.0, 1.0, bottom, height)
            pdf.line(x, y_low, x, y_high)
            pdf.circle(x, y, 2.2, fill=1, stroke=0)
        pdf.drawString(434, 258 - 12 * index, str(method)[:14])
    pdf.setFillColor("#202124")
    pdf.drawCentredString(left + width / 2, 24, x_label)
    pdf.saveState()
    pdf.translate(18, bottom + height / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, y_label)
    pdf.restoreState()


def _portability_figure(pdf: canvas.Canvas, frame: pd.DataFrame, palette: list[str]) -> None:
    labels = [f"{row.target_model} ({row.access_regime})" for row in frame.itertuples()]
    panel_width, panel_height, bottom = 150.0, max(120.0, 20.0 * len(labels)), 48.0
    for panel, (metric, low_col, high_col, title) in enumerate(
        (
            ("auroc_delta", "auroc_ci_low", "auroc_ci_high", "AUROC transfer change"),
            ("ece_delta", "ece_ci_low", "ece_ci_high", "ECE transfer change"),
        )
    ):
        left = 95.0 + panel * 255.0
        values = pd.concat([frame[metric], frame[low_col], frame[high_col]]).astype(float)
        bound = max(0.01, float(values.abs().max()) * 1.15)
        _axes(pdf, left, bottom, panel_width, panel_height, title)
        zero = _scale(0.0, -bound, bound, left, panel_width)
        pdf.setStrokeColor("#777777")
        pdf.setDash(2, 2)
        pdf.line(zero, bottom, zero, bottom + panel_height)
        pdf.setDash()
        for index, row in enumerate(frame.itertuples(index=False)):
            y = bottom + panel_height - 16.0 - index * 20.0
            low = _scale(float(getattr(row, low_col)), -bound, bound, left, panel_width)
            high = _scale(float(getattr(row, high_col)), -bound, bound, left, panel_width)
            point = _scale(float(getattr(row, metric)), -bound, bound, left, panel_width)
            color = palette[index % len(palette)]
            pdf.setStrokeColor(color)
            pdf.setFillColor(color)
            pdf.line(low, y, high, y)
            pdf.circle(point, y, 2.5, fill=1, stroke=0)
            if panel == 0:
                pdf.setFillColor("#202124")
                pdf.setFont("Helvetica", 7)
                pdf.drawRightString(left - 5, y - 2, labels[index][:30])


def _rq3_frontier_figure(pdf: canvas.Canvas, frame: pd.DataFrame, palette: list[str]) -> None:
    expected = {"success_cost", "risk_coverage"}
    if set(frame["panel"].astype(str)) != expected:
        raise ValueError(f"RQ3 frontier input panels must be {sorted(expected)}")
    panels = (
        (
            "success_cost",
            "Success versus normalized added cost",
            "Normalized added cost",
            "Success rate",
        ),
        ("risk_coverage", "Selective risk versus coverage", "Coverage", "Selective risk"),
    )
    for panel_index, (panel_id, title, x_label, y_label) in enumerate(panels):
        subset = frame[frame["panel"].astype(str) == panel_id].copy()
        left, bottom, width, height = 55.0 + panel_index * 260.0, 48.0, 205.0, 220.0
        _axes(pdf, left, bottom, width, height, title)
        x_values = pd.concat([subset["x"], pd.Series([0.0])]).astype(float)
        x_low, x_high = float(x_values.min()), float(x_values.max())
        if x_high <= x_low:
            x_high = x_low + 1.0
        pdf.setFont("Helvetica", 7)
        for series_index, (series, group) in enumerate(subset.groupby("series", sort=True)):
            rows = group.sort_values("x")
            color = palette[series_index % len(palette)]
            points = []
            for row in rows.itertuples(index=False):
                x = _scale(float(row.x), x_low, x_high, left, width)
                y = _scale(float(row.y), 0.0, 1.0, bottom, height)
                low = _scale(float(row.ci_low), 0.0, 1.0, bottom, height)
                high = _scale(float(row.ci_high), 0.0, 1.0, bottom, height)
                points.append((x, y, low, high))
            pdf.setStrokeColor(color)
            pdf.setFillColor(color)
            pdf.setLineWidth(1.2)
            for first, second in zip(points, points[1:], strict=False):
                pdf.line(first[0], first[1], second[0], second[1])
            for x, y, low, high in points:
                pdf.line(x, low, x, high)
                pdf.circle(x, y, 2.1, fill=1, stroke=0)
            pdf.drawString(
                left + width - 64,
                bottom + height - 10 - 11 * series_index,
                str(series)[:18],
            )
        pdf.setFillColor("#202124")
        pdf.drawCentredString(left + width / 2, 25, x_label)
        pdf.saveState()
        pdf.translate(left - 30, bottom + height / 2)
        pdf.rotate(90)
        pdf.drawCentredString(0, 0, y_label)
        pdf.restoreState()


def _rq2_decomposition_figure(pdf: canvas.Canvas, frame: pd.DataFrame) -> None:
    stages = sorted(
        set(frame["true_stage"].astype(str))
        | set(frame["predicted_stage"].astype(str))
    )
    if not stages:
        raise ValueError("RQ2 decomposition input has no stages")
    duplicated = frame.duplicated(["true_stage", "predicted_stage"])
    if duplicated.any():
        raise ValueError("RQ2 decomposition contains duplicate stage pairs")
    values = (
        frame.pivot(
            index="true_stage", columns="predicted_stage", values="proportion"
        )
        .reindex(index=stages, columns=stages, fill_value=0.0)
        .fillna(0.0)
    )
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError("RQ2 decomposition proportions must be in [0, 1]")
    row_sums = values.sum(axis=1)
    if not all(abs(float(total) - 1.0) <= 1e-6 for total in row_sums):
        raise ValueError("RQ2 decomposition rows must sum to one")
    left, bottom, size = 135.0, 58.0, 200.0
    cell = size / len(stages)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.setFillColor("#202124")
    pdf.drawString(left, bottom + size + 22, "Normalized failure-stage attribution")
    for row_index, true_stage in enumerate(stages):
        y = bottom + size - (row_index + 1) * cell
        pdf.setFont("Helvetica", 8)
        pdf.setFillColor("#202124")
        pdf.drawRightString(left - 6, y + cell / 2 - 2, true_stage[:18])
        for column_index, predicted_stage in enumerate(stages):
            x = left + column_index * cell
            value = float(values.loc[true_stage, predicted_stage])
            shade = 1.0 - 0.72 * value
            pdf.setFillColorRGB(shade, shade, shade)
            pdf.setStrokeColor("#FFFFFF")
            pdf.rect(x, y, cell, cell, fill=1, stroke=1)
            pdf.setFillColor("#FFFFFF" if value >= 0.55 else "#202124")
            pdf.drawCentredString(x + cell / 2, y + cell / 2 - 2, f"{value:.2f}")
    pdf.setFillColor("#202124")
    for column_index, stage in enumerate(stages):
        pdf.saveState()
        pdf.translate(left + (column_index + 0.5) * cell, bottom - 6)
        pdf.rotate(45)
        pdf.drawRightString(0, 0, stage[:18])
        pdf.restoreState()
    pdf.drawCentredString(left + size / 2, 22, "Predicted stage")
    pdf.saveState()
    pdf.translate(18, bottom + size / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, "Human-adjudicated stage")
    pdf.restoreState()


def _rq4_association_figure(pdf: canvas.Canvas, frame: pd.DataFrame, palette: list[str]) -> None:
    outcomes = sorted(frame["outcome"].astype(str).unique())
    categories = sorted(frame["category"].astype(str).unique())
    if not outcomes or not categories:
        raise ValueError("RQ4 association input is empty")
    if frame.duplicated(["category", "outcome"]).any():
        raise ValueError("RQ4 association input contains duplicate category/outcome pairs")
    panel_width = 440.0 / len(outcomes)
    bottom, height = 66.0, 160.0
    bounds = pd.concat([frame["ci_low"], frame["ci_high"], pd.Series([1.0])]).astype(float)
    if (bounds <= 0).any():
        raise ValueError("RQ4 ratio effects and confidence bounds must be positive")
    low, high = float(bounds.min()), float(bounds.max())
    if high <= low:
        high = low + 1.0
    for panel_index, outcome in enumerate(outcomes):
        subset = frame[frame["outcome"].astype(str) == outcome].set_index("category")
        left = 75.0 + panel_index * panel_width
        _axes(pdf, left, bottom, panel_width - 24.0, height, outcome[:24])
        reference = _scale(1.0, low, high, left, panel_width - 24.0)
        pdf.setStrokeColor("#777777")
        pdf.setDash(3, 2)
        pdf.line(reference, bottom, reference, bottom + height)
        pdf.setDash()
        pdf.setFillColor("#202124")
        pdf.setFont("Helvetica", 8)
        for tick in (low, (low + high) / 2.0, high):
            x = _scale(tick, low, high, left, panel_width - 24.0)
            pdf.drawCentredString(x, bottom - 13, f"{tick:.2f}")
        for category_index, category in enumerate(categories):
            if category not in subset.index:
                continue
            row = subset.loc[category]
            y = bottom + height - 18.0 - category_index * (height / max(1, len(categories)))
            x_low = _scale(float(row["ci_low"]), low, high, left, panel_width - 24.0)
            x_high = _scale(float(row["ci_high"]), low, high, left, panel_width - 24.0)
            point = _scale(float(row["effect"]), low, high, left, panel_width - 24.0)
            color = palette[category_index % len(palette)]
            pdf.setStrokeColor(color)
            pdf.setFillColor(color)
            pdf.line(x_low, y, x_high, y)
            pdf.circle(point, y, 2.4, fill=1, stroke=0)
            if panel_index == 0:
                pdf.setFillColor("#202124")
                pdf.setFont("Helvetica", 8)
                pdf.drawRightString(left - 5, y - 2, category[:20])
        pdf.setFillColor("#202124")
        pdf.setFont("Helvetica", 8)
        pdf.drawCentredString(left + (panel_width - 24.0) / 2, 28, "Adjusted effect ratio (95% CI)")


def render(
    figure_id: str,
    input_path: Path,
    output_path: Path,
    provenance_path: Path,
) -> dict[str, Any]:
    contract, style = load_contract(figure_id)
    frame = pd.read_csv(input_path)
    validate_input(frame, contract)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    required = {
        "analysis_commit",
        "run_manifest_sha256",
        "protocol_freeze_id",
        "generated_at_utc",
    }
    if any(not provenance.get(key) for key in required):
        raise ValueError("Figure provenance is incomplete")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(
        str(output_path),
        pagesize=(
            style["width_inches"] * POINTS_PER_INCH,
            style["height_inches"] * POINTS_PER_INCH,
        ),
        pageCompression=0,
        invariant=1,
    )
    pdf.setTitle(figure_id)
    palette = list(style["palette"])
    if figure_id == "rq1_early_warning":
        _line_figure(
            pdf,
            frame,
            x_column="checkpoint",
            y_column="risk",
            title="Failure risk across trajectory progress",
            palette=palette,
            x_label="Observed trajectory progress",
            y_label="Predicted failure risk",
        )
    elif figure_id == "rq1_reliability":
        _line_figure(
            pdf,
            frame,
            x_column="predicted_probability",
            y_column="observed_failure_rate",
            title="Reliability of predicted failure risk",
            palette=palette,
            x_label="Mean predicted failure probability",
            y_label="Observed failure rate",
            ideal_reference=True,
        )
    elif figure_id == "rq2_decomposition":
        _rq2_decomposition_figure(pdf, frame)
    elif figure_id == "rq3_frontiers":
        _rq3_frontier_figure(pdf, frame, palette)
    elif figure_id == "rq4_adjusted_associations":
        _rq4_association_figure(pdf, frame, palette)
    else:
        _portability_figure(pdf, frame, palette)
    pdf.showPage()
    pdf.save()
    metadata = {
        "schema_version": "tracecalib-final-figure-v1",
        "figure_id": figure_id,
        "manuscript_slot": contract["manuscript_slot"],
        "caption": contract["caption"],
        "input_sha256": sha256(input_path),
        "output_sha256": sha256(output_path),
        "rows": len(frame),
        **provenance,
    }
    metadata_path = output_path.with_suffix(".provenance.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    result = render(args.figure, args.input, args.output, args.provenance)
    print(json.dumps({key: result[key] for key in ("figure_id", "rows", "output_sha256")}))


if __name__ == "__main__":
    main()
