"""Summarize accepted Llama Mini-SWE resource differences on matched tasks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from math import ceil, floor, log10
from pathlib import Path

import numpy as np
from reportlab.pdfgen import canvas

from scripts.render_rq1_early_warning_figure import MM, _marker, _scale
from scripts.render_rq5_llama_mini_tranche import CONDITION_NAMES, render
from scripts.run_rq3_pro_v2_live_pair import write_json

METRICS = (
    ("input_tokens_including_probes", "Input tokens (thousands)", 1000),
    ("output_tokens_including_probes", "Output tokens (tokens)", 1),
    ("agent_and_probe_wall_seconds", "Agent and probe time (s)", 1),
)
CONTRASTS = ("ambiguous_specification", "retrieval_degradation")
RESAMPLES = 2000
SEED = 20260825


def compare(source: dict, accepted_blocks: int) -> dict:
    tasks = defaultdict(dict)
    for row in source["rows"]:
        conditions = tasks[row["task"]]
        if row["condition"] in conditions:
            raise ValueError("Duplicate matched condition")
        conditions[row["condition"]] = row
    order = sorted(tasks)
    if len(order) != accepted_blocks or any(set(t) != set(CONDITION_NAMES) for t in tasks.values()):
        raise ValueError("Each audited task must contribute exactly three conditions")
    groups = defaultdict(list)
    for i, task in enumerate(order):
        groups[task.split("__", 1)[0]].append(i)
    rng = np.random.default_rng(SEED)
    strata = [np.asarray(indices) for indices in groups.values()]
    sampled = np.concatenate(
        [rng.choice(group, size=(RESAMPLES, len(group)), replace=True) for group in strata], axis=1
    )
    signs = np.array(list(product((-1, 1), repeat=len(strata))))
    compared = []
    for condition, (metric, _label, _unit_scale) in product(CONTRASTS, METRICS):
        delta = np.array([tasks[i][condition][metric] - tasks[i]["clean"][metric] for i in order])
        if not np.isfinite(delta).all():
            raise ValueError("The validated resource comparison requires finite recorded resources")
        reps = np.median(delta[sampled], axis=1)
        value = float(np.median(delta))
        lower, upper = np.quantile(reps, [0.025, 0.975])
        sums = np.array([delta[group].sum() for group in strata])
        reference = np.abs(signs @ sums)
        raw_p = float(np.count_nonzero(reference >= abs(float(sums.sum())) - 1e-9) / len(reference))
        compared.append(
            {
                "condition": condition,
                "resource": metric,
                "median_paired_delta": value,
                "stratified_task_bootstrap_95_interval": [float(lower), float(upper)],
                "repository_sign_flip_mean_raw_p": raw_p,
            }
        )
    bound = 0.0
    for rank, row in enumerate(
        sorted(compared, key=lambda item: item["repository_sign_flip_mean_raw_p"])
    ):
        bound = max(
            bound, min(1.0, (len(compared) - rank) * row["repository_sign_flip_mean_raw_p"])
        )
        row["repository_sign_flip_mean_holm_p"] = bound
    return {
        "status": "FINAL_ACCEPTED_COHORT" if accepted_blocks == 30 else "ACCEPTED_BLOCK_SNAPSHOT",
        "accepted_tasks": accepted_blocks,
        "planned_tasks": 30,
        "repository_task_counts": {repo: len(indices) for repo, indices in groups.items()},
        "absolute_condition_totals": source["condition_totals"],
        "comparisons": compared,
        "bootstrap": {
            "unit": "matched task within the observed repositories",
            "draws": RESAMPLES,
            "seed": SEED,
            "interval": "percentile",
        },
        "p_value_method": (
            "Descriptive two-sided exact repository sign flips of task-weighted mean "
            "differences. Holm across six contrasts. Assumes repo-level symmetry."
        ),
        "calibration": {
            "status": "NOT_ESTIMATED",
            "reason": (
                "The separate extension has no frozen task-success probability series or fit."
            ),
        },
        "scope": (
            "Post-confirmatory Llama Mini-SWE. Resource contrasts describe the observed "
            "repository mix. Outcome counts do not establish transportability."
        ),
        "source_acceptance_sha256": source["audit_sha256"],
    }


def plot(result: dict, filename: Path) -> None:
    if filename.exists():
        raise FileExistsError(filename)
    width, height = 142 * MM, 49 * MM
    teal, ink, gray, grid = "#1F6F5F", "#171717", "#5E6462", "#E4E7E5"
    pdf = canvas.Canvas(str(filename), pagesize=(width, height), invariant=1)
    pdf.setTitle("Llama Mini-SWE matched resource differences")
    pdf.setFillColor(ink)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(8, height - 14, "Resource differences relative to clean")
    pdf.setFillColor(gray)
    pdf.setFont("Helvetica", 8)
    pdf.drawString(
        8,
        height - 27,
        f"{result['accepted_tasks']} matched tasks · paired medians and 95% intervals",
    )
    y_positions = (70, 51)
    for y, label in zip(y_positions, ("Ambiguous spec.", "Retrieval degradation"), strict=True):
        pdf.drawRightString(82, y - 2.6, label)
    for column, (metric, label, scale) in enumerate(METRICS):
        rows = [x for x in result["comparisons"] if x["resource"] == metric]
        assert [row["condition"] for row in rows] == list(CONTRASTS)
        values = [0.0]
        for row in rows:
            values.extend(value / scale for value in row["stratified_task_bootstrap_95_interval"])
            values.append(row["median_paired_delta"] / scale)
        span = max(values) - min(values)
        magnitude = 10 ** floor(log10(span / 3)) if span else 1
        step = magnitude * next((n for n in (1, 2, 5, 10) if n * magnitude >= span / 3), 10)
        low, high = floor(min(values) / step) * step, ceil(max(values) / step) * step
        if low == high:
            low, high = -step, step
        start, extent = 93 + column * 103, 83
        pdf.setFillColor(ink)
        pdf.setFont("Helvetica-Bold", 8)
        pdf.drawString(start, 98, label.split(" (")[0])
        ticks = np.arange(low, high + step / 2, step)
        pdf.setFont("Helvetica", 8)
        for tick in ticks:
            x = _scale(tick, low, high, start, extent)
            pdf.setStrokeColor(gray if abs(tick) < step / 100 else grid)
            pdf.setLineWidth(0.65 if abs(tick) < step / 100 else 0.45)
            pdf.line(x, 37, x, 89)
            pdf.setFillColor(gray)
            label_value = 0.0 if abs(tick) < step / 100 else tick
            pdf.drawCentredString(x, 25, f"{label_value:g}")
        pdf.setFillColor(ink)
        unit = {
            "input_tokens_including_probes": "Thousands",
            "output_tokens_including_probes": "Tokens",
            "agent_and_probe_wall_seconds": "Seconds",
        }[metric]
        pdf.drawCentredString(start + extent / 2, 12, unit)
        for y, row, marker in zip(y_positions, rows, ("circle", "diamond"), strict=True):
            lo, hi = row["stratified_task_bootstrap_95_interval"]
            pdf.setStrokeColor(teal)
            pdf.setLineWidth(1.25)
            pdf.line(
                _scale(lo / scale, low, high, start, extent),
                y,
                _scale(hi / scale, low, high, start, extent),
                y,
            )
            _marker(
                pdf,
                _scale(row["median_paired_delta"] / scale, low, high, start, extent),
                y,
                marker,
                teal,
            )
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(4, 31), default=30)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    source, _ = render(through=args.through)
    result = compare(source, args.through)
    if args.data.exists() or args.pdf.exists():
        raise FileExistsError("Preserve the previous analysis artifacts")
    plot(result, args.pdf)
    write_json(args.data, result)
