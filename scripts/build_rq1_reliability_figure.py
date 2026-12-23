"""Build the final RQ1 reliability artifact from immutable sealed-TEST predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas

from tracecalib.evaluation.metrics import expected_calibration_error

MM = 72.0 / 25.4
PAGE_WIDTH = 85.0 * MM
PAGE_HEIGHT = 92.0 * MM
METHODS = ("tracecalib_se", "verbal_confidence")
CHECKPOINT = 1.0
BINS = 10
RESAMPLES = 2_000
SEED = 20261004

DISPLAY = {
    "tracecalib_se": "TraceCalib-SE",
    "verbal_confidence": "Verbal confidence",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bin_ids(probabilities: np.ndarray) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, BINS + 1)
    return np.minimum(np.digitize(probabilities, edges[1:-1], right=True), BINS - 1)


def _validate(predictions: pd.DataFrame, metrics: pd.DataFrame, audit: dict) -> pd.DataFrame:
    if audit.get("status") != "SEALED_TEST_EVALUATED_ONCE":
        raise ValueError("sealed-TEST audit is not terminal")
    required = {
        "run_id",
        "repository",
        "checkpoint",
        "method",
        "failure_probability",
        "failure",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"prediction artifact missing columns: {sorted(missing)}")
    selected = predictions.loc[
        predictions["method"].isin(METHODS)
        & np.isclose(predictions["checkpoint"].astype(float), CHECKPOINT)
    ].copy()
    if set(selected["method"]) != set(METHODS):
        raise ValueError("both frozen reliability methods are required")
    if selected.duplicated(["run_id", "method"]).any():
        raise ValueError("duplicate terminal prediction per run/method")
    counts = selected.groupby("method")["run_id"].nunique().to_dict()
    if len(set(counts.values())) != 1 or next(iter(counts.values())) != audit["test_runs"]:
        raise ValueError("terminal prediction census does not match sealed-TEST audit")
    if set(selected["failure"].unique()) != {0, 1}:
        raise ValueError("reliability analysis requires both binary outcomes")
    if not np.isfinite(selected["failure_probability"]).all() or not selected[
        "failure_probability"
    ].between(0.0, 1.0).all():
        raise ValueError("failure probabilities must be finite and in [0,1]")
    terminal_metrics = metrics.loc[
        metrics["method"].isin(METHODS)
        & np.isclose(metrics["checkpoint"].astype(float), CHECKPOINT)
    ]
    if len(terminal_metrics) != len(METHODS):
        raise ValueError("terminal metric rows are incomplete")
    return selected


def _bootstrap_interval(
    frame: pd.DataFrame,
    *,
    bin_index: int,
    seed: int,
) -> tuple[float, float, int]:
    repositories = sorted(frame["repository"].unique())
    groups = {name: frame.loc[frame["repository"] == name].copy() for name in repositories}
    generator = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(RESAMPLES):
        selected = generator.choice(repositories, size=len(repositories), replace=True)
        sample = pd.concat([groups[name] for name in selected], ignore_index=True)
        probabilities = sample["failure_probability"].to_numpy(dtype=float)
        mask = _bin_ids(probabilities) == bin_index
        if np.any(mask):
            draws.append(float(sample.loc[mask, "failure"].mean()))
    if len(draws) < RESAMPLES // 2:
        raise ValueError(f"too few valid bootstrap draws for occupied bin {bin_index}")
    lower, upper = np.quantile(np.asarray(draws), [0.025, 0.975])
    return float(lower), float(upper), len(draws)


def aggregate(predictions: pd.DataFrame, metrics: pd.DataFrame, audit: dict) -> pd.DataFrame:
    selected = _validate(predictions, metrics, audit)
    rows: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, BINS + 1)
    for method_index, method in enumerate(METHODS):
        frame = selected.loc[selected["method"] == method].copy()
        probabilities = frame["failure_probability"].to_numpy(dtype=float)
        frame["bin_index"] = _bin_ids(probabilities)
        calculated_ece = expected_calibration_error(
            frame["failure"], frame["failure_probability"], bins=BINS
        )
        metric_ece = float(
            metrics.loc[
                (metrics["method"] == method)
                & np.isclose(metrics["checkpoint"].astype(float), CHECKPOINT),
                "ece",
            ].iloc[0]
        )
        if not np.isclose(calculated_ece, metric_ece, rtol=0.0, atol=1e-12):
            raise ValueError(f"reliability bins do not reproduce frozen ECE for {method}")
        for bin_index, group in frame.groupby("bin_index", sort=True):
            lower, upper, valid = _bootstrap_interval(
                frame,
                bin_index=int(bin_index),
                seed=SEED + 100 * method_index + int(bin_index),
            )
            rows.append(
                {
                    "method": method,
                    "checkpoint": CHECKPOINT,
                    "bin_index": int(bin_index),
                    "bin_lower": float(edges[int(bin_index)]),
                    "bin_upper": float(edges[int(bin_index) + 1]),
                    "predicted_probability": float(group["failure_probability"].mean()),
                    "observed_failure_rate": float(group["failure"].mean()),
                    "ci_low": lower,
                    "ci_high": upper,
                    "n": len(group),
                    "repository_count": int(group["repository"].nunique()),
                    "valid_bootstraps": valid,
                    "ece": metric_ece,
                }
            )
    return pd.DataFrame(rows).sort_values(["method", "bin_index"]).reset_index(drop=True)


def _scale(value: float, start: float, extent: float) -> float:
    return start + value * extent


def render(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(
        str(output_path),
        pagesize=(PAGE_WIDTH, PAGE_HEIGHT),
        pageCompression=0,
        invariant=1,
    )
    left, bottom, size = 38.0, 53.0, 155.0
    pdf.setFillColor("#171717")
    pdf.setFont("Helvetica-Bold", 9.8)
    pdf.drawString(25.0, PAGE_HEIGHT - 20.0, "Reliability evidence lies mostly at high risk")
    pdf.setFillColor("#5E6462")
    pdf.setFont("Helvetica", 8.0)
    pdf.drawString(25.0, PAGE_HEIGHT - 33.0, "Final checkpoint · 10 fixed equal-width bins")

    pdf.setStrokeColor("#E4E7E5")
    pdf.setLineWidth(0.55)
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        x = _scale(tick, left, size)
        y = _scale(tick, bottom, size)
        pdf.line(left, y, left + size, y)
        pdf.line(x, bottom, x, bottom + size)
        pdf.setFillColor("#5E6462")
        pdf.setFont("Helvetica", 7.8)
        pdf.drawCentredString(x, bottom - 13.0, f"{tick:.2g}")
        pdf.drawRightString(left - 5.0, y - 2.5, f"{tick:.2g}")
    pdf.setStrokeColor("#5E6462")
    pdf.setLineWidth(0.65)
    pdf.line(left, bottom, left, bottom + size)
    pdf.line(left, bottom, left + size, bottom)
    pdf.setStrokeColor("#B6B6B0")
    pdf.setLineWidth(0.85)
    pdf.setDash(4, 3)
    pdf.line(left, bottom, left + size, bottom + size)
    pdf.setDash()

    styles = {
        "tracecalib_se": ("#1F6F5F", 1.8, None, "circle"),
        "verbal_confidence": ("#404040", 1.15, (5, 2), "triangle"),
    }
    for method in METHODS:
        group = frame.loc[frame["method"] == method].sort_values("predicted_probability")
        color, width, dash, marker = styles[method]
        pdf.setStrokeColor(color)
        pdf.setFillColor(color)
        pdf.setLineWidth(width)
        pdf.setDash(*(dash or ()))
        points = [
            (
                _scale(float(row.predicted_probability), left, size),
                _scale(float(row.observed_failure_rate), bottom, size),
                _scale(float(row.ci_low), bottom, size),
                _scale(float(row.ci_high), bottom, size),
                int(row.n),
            )
            for row in group.itertuples(index=False)
        ]
        for first, second in zip(points, points[1:], strict=False):
            pdf.line(first[0], first[1], second[0], second[1])
        pdf.setDash()
        for x, y, low, high, support in points:
            pdf.setStrokeColor(color)
            pdf.setLineWidth(0.7)
            pdf.line(x, low, x, high)
            pdf.line(x - 2.0, low, x + 2.0, low)
            pdf.line(x - 2.0, high, x + 2.0, high)
            radius = min(4.6, 2.0 + np.sqrt(support) / 5.0)
            pdf.setFillColor(color)
            if marker == "circle":
                pdf.circle(x, y, radius, fill=1, stroke=0)
            else:
                path = pdf.beginPath()
                path.moveTo(x, y + radius)
                path.lineTo(x - radius, y - radius * 0.8)
                path.lineTo(x + radius, y - radius * 0.8)
                path.close()
                pdf.drawPath(path, fill=1, stroke=0)

    legend_y = bottom + size - 13.0
    for index, method in enumerate(METHODS):
        color, _, dash, marker = styles[method]
        y = legend_y - 14.0 * index
        pdf.setStrokeColor(color)
        pdf.setFillColor(color)
        pdf.setLineWidth(1.2)
        pdf.setDash(*(dash or ()))
        pdf.line(left + 8.0, y, left + 24.0, y)
        pdf.setDash()
        if marker == "circle":
            pdf.circle(left + 16.0, y, 2.6, fill=1, stroke=0)
        else:
            path = pdf.beginPath()
            path.moveTo(left + 16.0, y + 2.8)
            path.lineTo(left + 13.4, y - 2.1)
            path.lineTo(left + 18.6, y - 2.1)
            path.close()
            pdf.drawPath(path, fill=1, stroke=0)
        pdf.setFont("Helvetica-Bold" if method == "tracecalib_se" else "Helvetica", 8.0)
        pdf.drawString(left + 29.0, y - 2.5, DISPLAY[method])

    pdf.setFillColor("#5E6462")
    pdf.setFont("Helvetica", 8.0)
    pdf.drawCentredString(left + size / 2.0, 31.5, "Mean predicted failure probability")
    pdf.saveState()
    pdf.translate(12.5, bottom + size / 2.0)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, "Observed failure rate")
    pdf.restoreState()
    pdf.setFont("Helvetica", 7.0)
    pdf.drawString(
        25.0,
        15.5,
        "Marker size encodes bin n; whiskers: repository-bootstrap 95% CIs.",
    )
    pdf.drawString(25.0, 6.5, "Empty bins are omitted; sparse occupied bins remain visible.")
    pdf.showPage()
    pdf.save()


def build(
    predictions_path: Path,
    metrics_path: Path,
    audit_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    predictions = pd.read_parquet(predictions_path)
    metrics = pd.read_csv(metrics_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    reliability = aggregate(predictions, metrics, audit)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "rq1_reliability_bins.csv"
    pdf_path = output_dir / "fig6_rq1_reliability.pdf"
    reliability.to_csv(csv_path, index=False)
    render(reliability, pdf_path)
    metadata = {
        "schema_version": "tracecalib-rq1-reliability-v1",
        "status": "FINAL_SEALED_TEST_RELIABILITY",
        "prediction_source": str(predictions_path),
        "prediction_sha256": sha256(predictions_path),
        "metrics_source": str(metrics_path),
        "metrics_sha256": sha256(metrics_path),
        "sealed_test_audit_sha256": sha256(audit_path),
        "binning": "10 equal-width bins; empty bins omitted",
        "checkpoint": CHECKPOINT,
        "methods": list(METHODS),
        "bootstrap": {
            "unit": "repository",
            "resamples": RESAMPLES,
            "seed": SEED,
            "interval": "percentile 95% confidence interval",
        },
        "test_runs": audit["test_runs"],
        "output_csv": str(csv_path),
        "output_csv_sha256": sha256(csv_path),
        "output_pdf": str(pdf_path),
        "output_pdf_sha256": sha256(pdf_path),
        "fit_or_calibration_performed": False,
        "retuning_performed": False,
    }
    metadata_path = output_dir / "rq1_reliability.provenance.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.predictions, args.metrics, args.audit, args.output_dir)
    print(
        json.dumps(
            {
                "status": result["status"],
                "csv_sha256": result["output_csv_sha256"],
                "pdf_sha256": result["output_pdf_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
