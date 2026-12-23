"""Render the final RQ1 trajectory-progress figure from sealed TEST metrics.

The renderer is post-fit and descriptive. It reads the immutable metric table,
does not access raw outcomes or predictions, and performs no fitting, tuning,
threshold selection, or statistical testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

MM = 72.0 / 25.4
PAGE_WIDTH = 178.0 * MM
PAGE_HEIGHT = 96.0 * MM
CHECKPOINTS = (0.25, 0.50, 0.75, 1.00)
TRACE_METHOD = "tracecalib_se"
METHODS = (
    "sample_disagreement",
    "scalar_temporal_model",
    "self_consistency",
    "token_likelihood_entropy",
    TRACE_METHOD,
    "trajectory_statistics",
    "verbal_confidence",
)

DISPLAY = {
    TRACE_METHOD: "TraceCalib-SE",
    "verbal_confidence": "Verbal",
    "scalar_temporal_model": "Scalar temporal",
    "self_consistency": "Self-consistency",
    "trajectory_statistics": "Trajectory stats",
    "token_likelihood_entropy": "Likelihood entropy",
    "sample_disagreement": "Sample disagreement",
}

STYLES = {
    TRACE_METHOD: ("#1F6F5F", 1.8, None, "circle"),
    "verbal_confidence": ("#171717", 1.15, None, "square"),
    "scalar_temporal_model": ("#5E6462", 1.05, (5, 2), "triangle"),
    "self_consistency": ("#9EA3A1", 1.05, (2, 2), "diamond"),
    "trajectory_statistics": ("#171717", 1.15, None, "square"),
    "token_likelihood_entropy": ("#5E6462", 1.05, (5, 2), "triangle"),
    "sample_disagreement": ("#9EA3A1", 1.05, (2, 2), "diamond"),
}

PANELS = (
    (
        "Adaptive and confidence baselines",
        (TRACE_METHOD, "verbal_confidence", "scalar_temporal_model", "self_consistency"),
    ),
    (
        "Behavioral and endpoint baselines",
        (
            TRACE_METHOD,
            "trajectory_statistics",
            "token_likelihood_entropy",
            "sample_disagreement",
        ),
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"checkpoint", "method", "auroc", "auroc_lower", "auroc_upper"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"metric input missing columns: {sorted(missing)}")
    selected = frame.loc[frame["method"].isin(METHODS), list(required)].copy()
    selected["checkpoint"] = selected["checkpoint"].astype(float)
    expected = {(method, checkpoint) for method in METHODS for checkpoint in CHECKPOINTS}
    observed = {
        (str(row.method), float(row.checkpoint)) for row in selected.itertuples(index=False)
    }
    if observed != expected or len(selected) != len(expected):
        raise ValueError("metric input must contain one row per frozen method/checkpoint")
    numeric = selected[["auroc", "auroc_lower", "auroc_upper"]].astype(float)
    if numeric.isna().any().any() or ((numeric < 0.0) | (numeric > 1.0)).any().any():
        raise ValueError("AUROC estimates and intervals must be complete and in [0, 1]")
    if not (
        (selected["auroc_lower"] <= selected["auroc"])
        & (selected["auroc"] <= selected["auroc_upper"])
    ).all():
        raise ValueError("AUROC point estimates must lie within their intervals")
    return selected


def _scale(value: float, low: float, high: float, start: float, extent: float) -> float:
    return start + (value - low) / (high - low) * extent


def _marker(pdf: canvas.Canvas, x: float, y: float, kind: str, color: str) -> None:
    pdf.setFillColor(color)
    pdf.setStrokeColor(color)
    if kind == "circle":
        pdf.circle(x, y, 2.2, fill=1, stroke=0)
    elif kind == "square":
        pdf.rect(x - 1.8, y - 1.8, 3.6, 3.6, fill=1, stroke=0)
    elif kind == "triangle":
        path = pdf.beginPath()
        path.moveTo(x, y + 2.4)
        path.lineTo(x - 2.2, y - 1.8)
        path.lineTo(x + 2.2, y - 1.8)
        path.close()
        pdf.drawPath(path, fill=1, stroke=0)
    else:
        path = pdf.beginPath()
        path.moveTo(x, y + 2.5)
        path.lineTo(x - 2.1, y)
        path.lineTo(x, y - 2.5)
        path.lineTo(x + 2.1, y)
        path.close()
        pdf.drawPath(path, fill=1, stroke=0)


def _separate_labels(values: list[tuple[str, float]], minimum_gap: float) -> dict[str, float]:
    ordered = sorted(values, key=lambda item: item[1])
    adjusted: list[list[Any]] = [[name, value] for name, value in ordered]
    for index in range(1, len(adjusted)):
        adjusted[index][1] = max(adjusted[index][1], adjusted[index - 1][1] + minimum_gap)
    overflow = adjusted[-1][1] - 0.93
    if overflow > 0:
        for item in adjusted:
            item[1] -= overflow
    underflow = 0.30 - adjusted[0][1]
    if underflow > 0:
        for item in adjusted:
            item[1] += underflow
    return {str(name): float(value) for name, value in adjusted}


def _draw_panel(
    pdf: canvas.Canvas,
    frame: pd.DataFrame,
    *,
    left: float,
    bottom: float,
    width: float,
    height: float,
    title: str,
    methods: tuple[str, ...],
    show_y_labels: bool,
) -> None:
    data_width = width - 79.0
    y_low, y_high = 0.30, 0.94
    pdf.setFillColor("#171717")
    pdf.setFont("Helvetica-Bold", 8.4)
    pdf.drawString(left, bottom + height + 15.0, title)

    pdf.setStrokeColor("#E4E7E5")
    pdf.setLineWidth(0.55)
    for tick in (0.3, 0.5, 0.7, 0.9):
        y = _scale(tick, y_low, y_high, bottom, height)
        pdf.line(left, y, left + data_width, y)
        if show_y_labels:
            pdf.setFillColor("#5E6462")
            pdf.setFont("Helvetica", 8.0)
            pdf.drawRightString(left - 5.0, y - 2.5, f"{tick:.1f}")

    pdf.setStrokeColor("#5E6462")
    pdf.setLineWidth(0.65)
    pdf.line(left, bottom, left, bottom + height)
    pdf.line(left, bottom, left + data_width, bottom)
    for checkpoint in CHECKPOINTS:
        x = _scale(checkpoint, 0.25, 1.0, left, data_width)
        pdf.setFillColor("#5E6462")
        pdf.setFont("Helvetica", 8.0)
        pdf.drawCentredString(x, bottom - 14.0, f"{int(checkpoint * 100)}")

    endpoints: list[tuple[str, float]] = []
    endpoint_xy: dict[str, tuple[float, float]] = {}
    for method in methods:
        rows = frame.loc[frame["method"] == method].sort_values("checkpoint")
        color, line_width, dash, marker = STYLES[method]
        pdf.setStrokeColor(color)
        pdf.setLineWidth(line_width)
        pdf.setDash(*(dash or ()))
        points: list[tuple[float, float]] = []
        for row in rows.itertuples(index=False):
            x = _scale(float(row.checkpoint), 0.25, 1.0, left, data_width)
            y = _scale(float(row.auroc), y_low, y_high, bottom, height)
            low = _scale(float(row.auroc_lower), y_low, y_high, bottom, height)
            high = _scale(float(row.auroc_upper), y_low, y_high, bottom, height)
            pdf.setLineWidth(0.65)
            pdf.line(x, low, x, high)
            pdf.line(x - 2.2, low, x + 2.2, low)
            pdf.line(x - 2.2, high, x + 2.2, high)
            points.append((x, y))
        pdf.setLineWidth(line_width)
        for first, second in zip(points, points[1:], strict=False):
            pdf.line(first[0], first[1], second[0], second[1])
        pdf.setDash()
        for x, y in points:
            _marker(pdf, x, y, marker, color)
        endpoint_value = float(rows.iloc[-1]["auroc"])
        endpoints.append((method, endpoint_value))
        endpoint_xy[method] = points[-1]

    adjusted = _separate_labels(endpoints, minimum_gap=0.038)
    label_x = left + data_width + 5.0
    for method in methods:
        color = STYLES[method][0]
        source_x, source_y = endpoint_xy[method]
        label_y = _scale(adjusted[method], y_low, y_high, bottom, height)
        pdf.setStrokeColor("#B6B6B0")
        pdf.setLineWidth(0.45)
        pdf.line(source_x + 2.5, source_y, label_x - 2.0, label_y)
        pdf.setFillColor(color)
        font_name = "Helvetica-Bold" if method == TRACE_METHOD else "Helvetica"
        font_size = 7.2
        pdf.setFont(font_name, font_size)
        label = DISPLAY[method]
        max_width = width - data_width - 6.0
        while stringWidth(label, font_name, font_size) > max_width and len(label) > 8:
            label = label[:-2] + "…"
        pdf.drawString(label_x, label_y - 2.4, label)


def render(metrics_path: Path, output_path: Path, provenance_path: Path) -> dict[str, Any]:
    frame = _validate(pd.read_csv(metrics_path))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("status") != "SEALED_TEST_EVALUATED_ONCE":
        raise ValueError("provenance must be the terminal sealed-TEST audit")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(
        str(output_path),
        pagesize=(PAGE_WIDTH, PAGE_HEIGHT),
        pageCompression=0,
        invariant=1,
    )
    pdf.setTitle("RQ1 trajectory-progress discrimination")
    pdf.setFillColor("#171717")
    pdf.setFont("Helvetica-Bold", 10.2)
    pdf.drawString(37.0, PAGE_HEIGHT - 22.0, "TraceCalib-SE leads only at the final checkpoint")
    pdf.setFont("Helvetica", 8.0)
    pdf.setFillColor("#5E6462")
    pdf.drawString(
        37.0,
        PAGE_HEIGHT - 35.0,
        "AUROC across frozen trajectory checkpoints; higher is better",
    )

    panel_bottom = 49.0
    panel_height = 150.0
    panel_width = 218.0
    for index, (title, methods) in enumerate(PANELS):
        _draw_panel(
            pdf,
            frame,
            left=37.0 + index * 235.0,
            bottom=panel_bottom,
            width=panel_width,
            height=panel_height,
            title=title,
            methods=methods,
            show_y_labels=index == 0,
        )
    pdf.setFillColor("#5E6462")
    pdf.setFont("Helvetica", 8.0)
    pdf.drawCentredString(PAGE_WIDTH / 2.0, 26.0, "Observed trajectory progress (%)")
    pdf.saveState()
    pdf.translate(12.0, panel_bottom + panel_height / 2.0)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, "AUROC")
    pdf.restoreState()
    pdf.setFont("Helvetica", 7.5)
    pdf.drawString(
        37.0,
        10.5,
        "143 TEST runs; whiskers: repository-bootstrap 95% CIs. "
        "Primary 50% tests: 0/12 Holm rejections.",
    )
    pdf.showPage()
    pdf.save()

    metadata = {
        "schema_version": "tracecalib-rq1-early-warning-figure-v1",
        "status": "FINAL_SEALED_TEST_FIGURE",
        "source": str(metrics_path),
        "source_sha256": sha256(metrics_path),
        "sealed_test_audit_sha256": sha256(provenance_path),
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "rows": len(frame),
        "methods": list(METHODS),
        "checkpoints": list(CHECKPOINTS),
        "metric": "AUROC",
        "interval": "repository-bootstrap 95% confidence interval",
        "test_runs": provenance["test_runs"],
        "fit_or_calibration_performed": False,
        "retuning_performed": False,
    }
    metadata_path = output_path.with_suffix(".provenance.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    result = render(args.metrics, args.output, args.provenance)
    print(json.dumps({key: result[key] for key in ("status", "rows", "output_sha256")}))


if __name__ == "__main__":
    main()
