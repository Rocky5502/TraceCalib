"""Leakage-safe candidate calibration helpers for RQ3 selective control."""

from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from tracecalib.control.rq3 import Partition

FORBIDDEN_CALIBRATION_FIELDS = frozenset(
    {
        "gold_patch",
        "gold_files",
        "hidden_tests",
        "hidden_test_outcomes",
        "post_intervention_outcome",
    }
)


def deterministic_random_seed(protocol_id: str, domain: str) -> int:
    """Derive an outcome-independent, reproducible 31-bit seed."""
    if not protocol_id or not domain:
        raise ValueError("protocol_id and random-seed domain are required")
    digest = hashlib.sha256(f"{protocol_id}:{domain}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def _balanced_accuracy(labels: Sequence[bool], predictions: Sequence[bool]) -> float:
    positives = [index for index, value in enumerate(labels) if value]
    negatives = [index for index, value in enumerate(labels) if not value]
    if not positives or not negatives:
        raise ValueError("threshold calibration requires both outcome classes")
    sensitivity = sum(predictions[index] for index in positives) / len(positives)
    specificity = sum(not predictions[index] for index in negatives) / len(negatives)
    return (sensitivity + specificity) / 2.0


def select_binary_threshold(
    scores: Sequence[float],
    labels: Sequence[bool],
    grid: Sequence[float],
    *,
    positive_if_high: bool,
    tie_break: str,
) -> dict[str, float]:
    """Select a candidate threshold using calibration labels only."""
    if len(scores) != len(labels) or not scores:
        raise ValueError("scores and labels must be non-empty and aligned")
    if tie_break not in {"highest_threshold", "lowest_threshold"}:
        raise ValueError("unsupported threshold tie break")
    values = [float(value) for value in scores]
    thresholds = sorted({float(value) for value in grid})
    if not thresholds or any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("scores and threshold grid must lie in [0, 1]")
    candidates: list[tuple[float, float]] = []
    for threshold in thresholds:
        predictions = [
            value >= threshold if positive_if_high else value < threshold for value in values
        ]
        candidates.append((_balanced_accuracy(labels, predictions), threshold))
    reverse_threshold = tie_break == "highest_threshold"
    best_score = max(score for score, _ in candidates)
    tied = [threshold for score, threshold in candidates if score == best_score]
    selected = max(tied) if reverse_threshold else min(tied)
    return {"threshold": selected, "balanced_accuracy": best_score}


def select_stage_threshold(
    confidences: Sequence[float],
    correct: Sequence[bool],
    grid: Sequence[float],
    *,
    minimum_precision: float,
) -> dict[str, float | int]:
    """Choose the broadest stage-action coverage meeting calibration precision."""
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("stage confidence and correctness rows must be non-empty and aligned")
    if not 0 <= minimum_precision <= 1:
        raise ValueError("minimum_precision must lie in [0, 1]")
    candidates: list[dict[str, float | int]] = []
    for threshold in sorted({float(value) for value in grid}):
        selected = [index for index, value in enumerate(confidences) if value >= threshold]
        if not selected:
            continue
        precision = sum(correct[index] for index in selected) / len(selected)
        if precision >= minimum_precision:
            candidates.append(
                {
                    "threshold": threshold,
                    "precision": precision,
                    "selected": len(selected),
                }
            )
    if not candidates:
        raise ValueError("no stage-confidence threshold meets the minimum precision")
    return max(candidates, key=lambda row: (int(row["selected"]), -float(row["threshold"])))


def candidate_cost_vector(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Construct an explicitly non-frozen inverse-median local-resource vector."""
    dimensions = (
        "input_tokens",
        "output_tokens",
        "tests",
        "wall_seconds",
        "provider_cost_usd",
        "local_gpu_seconds",
        "local_cpu_seconds",
    )
    materialized = list(rows)
    if not materialized:
        raise ValueError("cost-vector preparation requires eligible rows")
    references: dict[str, float | None] = {}
    weights: dict[str, float] = {}
    unavailable: list[str] = []
    for dimension in dimensions:
        observed = [
            float(row[dimension])
            for row in materialized
            if row.get(dimension) is not None
            and math.isfinite(float(row[dimension]))
            and float(row[dimension]) > 0
        ]
        if not observed:
            references[dimension] = None
            weights[dimension] = 0.0
            unavailable.append(dimension)
            continue
        reference = float(statistics.median(observed))
        references[dimension] = reference
        weights[dimension] = 1.0 / reference
    return {
        "status": "CANDIDATE_NOT_FROZEN",
        "method": "inverse_positive_median_resource_normalization",
        "normalization_references": references,
        "weights": weights,
        "unavailable_dimensions": unavailable,
        "component_costs_remain_separately_reportable": True,
    }


def calibrate_policy_candidates(
    artifact: Mapping[str, Any],
    *,
    risk_grid: Sequence[float],
    final_confidence_grid: Sequence[float],
    stage_confidence_grid: Sequence[float],
    minimum_stage_precision: float,
    random_seed: int,
) -> dict[str, Any]:
    """Calibrate candidates while enforcing train-fit/calibration-only provenance."""
    if artifact.get("sealed_test_outcomes_used") is not False:
        raise ValueError("sealed-test outcomes must remain explicitly unused")
    if set(artifact.get("fit_partitions") or []) != {Partition.TRAIN.value}:
        raise ValueError("risk/stage models must be fit on train only")
    leaked = FORBIDDEN_CALIBRATION_FIELDS.intersection(
        str(key).lower() for key in artifact
    )
    if leaked:
        raise ValueError(f"calibration artifact contains forbidden fields: {sorted(leaked)}")
    rows = list(artifact.get("rows") or [])
    if not rows or any(row.get("partition") != Partition.CALIBRATION.value for row in rows):
        raise ValueError("threshold rows must contain calibration partition only")
    required = {"risk_score", "final_confidence", "failure"}
    if any(required.difference(row) for row in rows):
        raise ValueError("calibration rows are missing required prediction fields")
    stage_rows = list(artifact.get("stage_rows") or rows)
    if not stage_rows or any(
        row.get("partition") != Partition.CALIBRATION.value for row in stage_rows
    ):
        raise ValueError("stage-threshold rows must contain calibration partition only")
    if any({"stage_confidence", "stage_correct"}.difference(row) for row in stage_rows):
        raise ValueError("stage calibration rows are missing required prediction fields")
    labels = [bool(row["failure"]) for row in rows]
    risk = select_binary_threshold(
        [float(row["risk_score"]) for row in rows],
        labels,
        risk_grid,
        positive_if_high=True,
        tie_break="highest_threshold",
    )
    confidence = select_binary_threshold(
        [float(row["final_confidence"]) for row in rows],
        labels,
        final_confidence_grid,
        positive_if_high=False,
        tie_break="lowest_threshold",
    )
    stage = select_stage_threshold(
        [float(row["stage_confidence"]) for row in stage_rows],
        [bool(row["stage_correct"]) for row in stage_rows],
        stage_confidence_grid,
        minimum_precision=minimum_stage_precision,
    )
    intervention_rate = sum(
        float(row["risk_score"]) >= float(risk["threshold"]) for row in rows
    ) / len(rows)
    return {
        "status": "CANDIDATE_NOT_FROZEN",
        "sealed_test_outcomes_used": False,
        "fit_partitions": [Partition.TRAIN.value],
        "threshold_partition": Partition.CALIBRATION.value,
        "risk_threshold": risk,
        "final_confidence_threshold": confidence,
        "stage_confidence_threshold": stage,
        "random_matched_budget": {
            "intervention_rate": intervention_rate,
            "random_seed": random_seed,
        },
    }
