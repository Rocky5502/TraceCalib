from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .metrics import expected_calibration_error

MULTIPLE_TESTING_COLUMNS = (
    "RQ",
    "endpoint",
    "comparison",
    "test",
    "effect_size",
    "raw_p",
    "adjusted_p",
    "ci_low",
    "ci_high",
    "analysis_commit",
    "protocol_id",
)

SENSITIVITY_ANALYSIS_COLUMNS = (
    "RQ",
    "analysis_id",
    "endpoint",
    "primary_analysis",
    "sensitivity_analysis",
    "trigger",
    "status",
    "result_path",
    "analysis_commit",
    "protocol_id",
)


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    cluster_count: int
    resamples: int
    seed: int


@dataclass(frozen=True)
class PairedComparison:
    """Repository-aware comparison after repeated seeds are averaged by task."""

    estimate: float
    lower: float
    upper: float
    p_value: float
    confidence: float
    repository_count: int
    task_count: int
    matched_repeat_count: int
    resamples: int
    permutations: int
    seed: int


@dataclass(frozen=True)
class CliffsDelta:
    delta: float
    magnitude: str
    first_count: int
    second_count: int


@dataclass(frozen=True)
class DeLongComparison:
    auc_first: float
    auc_second: float
    difference: float
    standard_error: float
    z_score: float
    p_value: float
    lower: float
    upper: float
    confidence: float
    observation_count: int


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Return Holm-adjusted p-values in the input order."""
    values = np.asarray(list(p_values), dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("at least one p-value is required")
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must be finite and lie in [0, 1]")

    order = np.argsort(values, kind="stable")
    ordered = values[order]
    scaled = (values.size - np.arange(values.size)) * ordered
    adjusted_ordered = np.minimum(1.0, np.maximum.accumulate(scaled))
    adjusted = np.empty_like(adjusted_ordered)
    adjusted[order] = adjusted_ordered
    return adjusted


def clustered_bootstrap_interval(
    frame: pd.DataFrame,
    *,
    cluster: str,
    statistic: Callable[[pd.DataFrame], float],
    resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    """Percentile interval from whole-cluster resampling.

    Every draw includes every row in a sampled cluster. Consequently, repeated
    seeds, perturbations, and paired reruns remain correlated when ``cluster`` is
    the repository (or another prespecified original sampling unit).
    """
    _validate_bootstrap_arguments(frame, cluster, resamples, confidence)
    groups = [group.copy() for _, group in frame.groupby(cluster, sort=True)]
    estimate = float(statistic(frame))
    if not np.isfinite(estimate):
        raise ValueError("statistic returned a non-finite point estimate")

    generator = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=float)
    for index in range(resamples):
        selected = generator.integers(0, len(groups), size=len(groups))
        sample = pd.concat([groups[item] for item in selected], ignore_index=True)
        draws[index] = float(statistic(sample))
    if not np.isfinite(draws).all():
        raise ValueError("statistic returned a non-finite bootstrap replicate")

    lower, upper = _percentile_bounds(draws, confidence)
    return BootstrapInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=confidence,
        cluster_count=len(groups),
        resamples=resamples,
        seed=seed,
    )


def repository_grouped_bootstrap_interval(
    frame: pd.DataFrame,
    *,
    statistic: Callable[[pd.DataFrame], float],
    repository: str = "repository",
    resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    """Explicit repository-grouped alias used by prespecified result generators."""
    return clustered_bootstrap_interval(
        frame,
        cluster=repository,
        statistic=statistic,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def aggregate_repeated_seed_pairs(
    frame: pd.DataFrame,
    *,
    baseline: str,
    treatment: str,
    repository: str = "repository",
    task: str = "task_id",
    seed_column: str = "seed",
    condition: str = "condition",
    value: str = "value",
) -> pd.DataFrame:
    """Match conditions by task and seed, then average repeats within original task.

    This prevents seeds or perturbations from being treated as independent tasks.
    Duplicate observations for a task/seed/condition are rejected rather than
    silently averaged. The returned grain is one row per original task.
    """
    if baseline == treatment:
        raise ValueError("baseline and treatment must be different conditions")
    required = (repository, task, seed_column, condition, value)
    _require_columns(frame, required)
    selected = frame.loc[frame[condition].isin([baseline, treatment]), list(required)].copy()
    if selected.empty:
        raise ValueError("no rows match the requested conditions")
    if selected[list(required)].isna().any().any():
        raise ValueError("paired comparison fields cannot contain missing values")
    selected[value] = pd.to_numeric(selected[value], errors="raise")
    if not np.isfinite(selected[value].to_numpy(dtype=float)).all():
        raise ValueError("paired values must be finite")

    identity = [repository, task, seed_column, condition]
    if selected.duplicated(identity).any():
        raise ValueError("duplicate task/seed/condition observations are not allowed")
    repositories_per_task = selected.groupby(task, sort=False)[repository].nunique()
    if (repositories_per_task != 1).any():
        raise ValueError("each task must belong to exactly one repository")

    wide = selected.pivot(index=[repository, task, seed_column], columns=condition, values=value)
    if baseline not in wide.columns or treatment not in wide.columns:
        raise ValueError("both requested conditions must be present")
    if wide[[baseline, treatment]].isna().any().any():
        raise ValueError("every task/seed must have both requested conditions")
    wide = wide.reset_index()
    wide["difference"] = wide[treatment] - wide[baseline]

    task_level = (
        wide.groupby([repository, task], sort=True, as_index=False)
        .agg(
            baseline_value=(baseline, "mean"),
            treatment_value=(treatment, "mean"),
            difference=("difference", "mean"),
            matched_repeat_count=(seed_column, "size"),
        )
        .reset_index(drop=True)
    )
    return task_level


def paired_task_comparison(
    frame: pd.DataFrame,
    *,
    baseline: str,
    treatment: str,
    repository: str = "repository",
    task: str = "task_id",
    seed_column: str = "seed",
    condition: str = "condition",
    value: str = "value",
    resamples: int = 2_000,
    permutations: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedComparison:
    """Compare matched policies with task weighting and repository-cluster inference.

    Repeated seeds are first averaged within task. The confidence interval uses
    whole-repository bootstrap draws. The two-sided randomization test flips all
    task differences from a repository together, retaining within-repository
    dependence. Exact sign enumeration is used when it fits the requested budget.
    """
    if permutations < 1:
        raise ValueError("permutations must be positive")
    task_level = aggregate_repeated_seed_pairs(
        frame,
        baseline=baseline,
        treatment=treatment,
        repository=repository,
        task=task,
        seed_column=seed_column,
        condition=condition,
        value=value,
    )
    interval = repository_grouped_bootstrap_interval(
        task_level,
        repository=repository,
        statistic=lambda sample: float(sample["difference"].mean()),
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    p_value, actual_permutations = _repository_sign_flip_p_value(
        task_level,
        repository=repository,
        permutations=permutations,
        seed=seed,
    )
    return PairedComparison(
        estimate=interval.estimate,
        lower=interval.lower,
        upper=interval.upper,
        p_value=p_value,
        confidence=confidence,
        repository_count=interval.cluster_count,
        task_count=len(task_level),
        matched_repeat_count=int(task_level["matched_repeat_count"].sum()),
        resamples=resamples,
        permutations=actual_permutations,
        seed=seed,
    )


def cliffs_delta(first: Iterable[float], second: Iterable[float]) -> CliffsDelta:
    """Compute Cliff's delta and its conventional absolute-magnitude category."""
    left = _finite_vector(first, "first")
    right = np.sort(_finite_vector(second, "second"))
    greater = np.searchsorted(right, left, side="left").sum()
    less = (right.size - np.searchsorted(right, left, side="right")).sum()
    delta = float((greater - less) / (left.size * right.size))
    absolute = abs(delta)
    if absolute < 0.147:
        magnitude = "negligible"
    elif absolute < 0.33:
        magnitude = "small"
    elif absolute < 0.474:
        magnitude = "medium"
    else:
        magnitude = "large"
    return CliffsDelta(
        delta=delta,
        magnitude=magnitude,
        first_count=int(left.size),
        second_count=int(right.size),
    )


def delong_roc_comparison(
    outcomes: Iterable[int],
    first_scores: Iterable[float],
    second_scores: Iterable[float],
    *,
    confidence: float = 0.95,
) -> DeLongComparison:
    """Paired DeLong comparison for two AUROCs on the same observations.

    DeLong is appropriate only for paired discrimination estimates. It is not
    used for calibration, unmatched samples, or clustered repeated-seed claims;
    those require the repository-grouped procedures above.
    """
    raw_y = np.asarray(list(outcomes), dtype=float)
    first = np.asarray(list(first_scores), dtype=float)
    second = np.asarray(list(second_scores), dtype=float)
    if (
        raw_y.ndim != 1
        or raw_y.size == 0
        or first.shape != raw_y.shape
        or second.shape != raw_y.shape
    ):
        raise ValueError("outcomes and both score vectors must have identical non-empty shape")
    if not np.isfinite(raw_y).all() or not set(np.unique(raw_y)).issubset({0.0, 1.0}):
        raise ValueError("outcomes must be binary values in {0, 1}")
    y = raw_y.astype(int)
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("scores must be finite")
    positives = int(y.sum())
    negatives = int(y.size - positives)
    if positives < 2 or negatives < 2:
        raise ValueError("DeLong comparison requires at least two observations per outcome class")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")

    order = np.argsort(-y, kind="stable")
    aucs, covariance = _fast_delong(np.vstack([first[order], second[order]]), positives)
    difference = float(aucs[0] - aucs[1])
    contrast = np.array([1.0, -1.0])
    variance = float(contrast @ covariance @ contrast)
    if variance < -1e-12:
        raise ValueError("DeLong covariance produced a negative contrast variance")
    standard_error = math.sqrt(max(0.0, variance))
    if standard_error == 0.0:
        z_score = 0.0 if difference == 0.0 else math.copysign(math.inf, difference)
        p_value = 1.0 if difference == 0.0 else 0.0
    else:
        z_score = difference / standard_error
        p_value = math.erfc(abs(z_score) / math.sqrt(2.0))
    critical = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    return DeLongComparison(
        auc_first=float(aucs[0]),
        auc_second=float(aucs[1]),
        difference=difference,
        standard_error=standard_error,
        z_score=z_score,
        p_value=float(p_value),
        lower=difference - critical * standard_error,
        upper=difference + critical * standard_error,
        confidence=confidence,
        observation_count=int(y.size),
    )


def calibration_confidence_intervals(
    frame: pd.DataFrame,
    *,
    outcome: str = "outcome",
    probability: str = "probability",
    repository: str = "repository",
    task: str | None = None,
    metrics: Sequence[str] = ("brier", "ece", "calibration_intercept", "calibration_slope"),
    bins: int = 10,
    resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, BootstrapInterval]:
    """Repository-bootstrap confidence intervals for prespecified calibration metrics.

    When ``task`` is supplied, repeated predictions are averaged to one probability
    per original task before inference. The task outcome and repository must be
    invariant across repeats. Without ``task``, all rows remain in the point
    estimate while repository resampling still retains their dependence.
    """
    _require_columns(frame, (outcome, probability, repository))
    analysis_frame = frame
    if task is not None:
        analysis_frame = aggregate_repeated_predictions(
            frame,
            repository=repository,
            task=task,
            outcome=outcome,
            probability=probability,
        )
    _validate_bootstrap_arguments(analysis_frame, repository, resamples, confidence)
    y = pd.to_numeric(analysis_frame[outcome], errors="raise").to_numpy(dtype=float)
    p = pd.to_numeric(analysis_frame[probability], errors="raise").to_numpy(dtype=float)
    _validate_binary_probabilities(y, p)
    if bins < 1:
        raise ValueError("bins must be positive")
    supported = {"brier", "ece", "calibration_intercept", "calibration_slope"}
    requested = tuple(dict.fromkeys(metrics))
    if not requested or not set(requested).issubset(supported):
        raise ValueError(f"metrics must be a non-empty subset of {sorted(supported)}")

    def values(sample: pd.DataFrame) -> Mapping[str, float]:
        sample_y = sample[outcome].to_numpy(dtype=float)
        sample_p = sample[probability].to_numpy(dtype=float)
        all_values = {
            "brier": float(np.mean((sample_p - sample_y) ** 2)),
            "ece": expected_calibration_error(sample_y, sample_p, bins=bins),
        }
        if {"calibration_intercept", "calibration_slope"}.intersection(requested):
            intercept, slope = _calibration_parameters(sample_y, sample_p)
            all_values["calibration_intercept"] = intercept
            all_values["calibration_slope"] = slope
        return {name: all_values[name] for name in requested}

    point = values(analysis_frame)
    groups = [group.copy() for _, group in analysis_frame.groupby(repository, sort=True)]
    generator = np.random.default_rng(seed)
    draws = {name: np.empty(resamples, dtype=float) for name in requested}
    completed = 0
    attempts = 0
    maximum_attempts = max(resamples * 20, resamples + 100)
    while completed < resamples and attempts < maximum_attempts:
        attempts += 1
        selected = generator.integers(0, len(groups), size=len(groups))
        sample = pd.concat([groups[item] for item in selected], ignore_index=True)
        try:
            replicate = values(sample)
        except ValueError:
            continue
        if not all(np.isfinite(item) for item in replicate.values()):
            continue
        for name, item in replicate.items():
            draws[name][completed] = item
        completed += 1
    if completed < resamples:
        raise ValueError(
            "insufficient valid repository-bootstrap calibration replicates; "
            f"obtained {completed} of {resamples} in {attempts} attempts"
        )

    intervals: dict[str, BootstrapInterval] = {}
    for name in requested:
        lower, upper = _percentile_bounds(draws[name], confidence)
        intervals[name] = BootstrapInterval(
            estimate=float(point[name]),
            lower=lower,
            upper=upper,
            confidence=confidence,
            cluster_count=len(groups),
            resamples=resamples,
            seed=seed,
        )
    return intervals


def aggregate_repeated_predictions(
    frame: pd.DataFrame,
    *,
    repository: str = "repository",
    task: str = "task_id",
    outcome: str = "outcome",
    probability: str = "probability",
) -> pd.DataFrame:
    """Collapse repeated seeds/perturbations to one calibrated prediction per task."""
    _require_columns(frame, (repository, task, outcome, probability))
    selected = frame[[repository, task, outcome, probability]].copy()
    if selected.isna().any().any():
        raise ValueError("repeated prediction fields cannot contain missing values")
    selected[outcome] = pd.to_numeric(selected[outcome], errors="raise")
    selected[probability] = pd.to_numeric(selected[probability], errors="raise")
    if (selected.groupby(task, sort=False)[repository].nunique() != 1).any():
        raise ValueError("each task must belong to exactly one repository")
    if (selected.groupby([repository, task], sort=False)[outcome].nunique() != 1).any():
        raise ValueError("the outcome must be invariant across task repeats")
    collapsed = (
        selected.groupby([repository, task], sort=True, as_index=False)
        .agg(
            **{
                outcome: (outcome, "first"),
                probability: (probability, "mean"),
                "repeat_count": (probability, "size"),
            }
        )
        .reset_index(drop=True)
    )
    y = collapsed[outcome].to_numpy(dtype=float)
    p = collapsed[probability].to_numpy(dtype=float)
    _validate_binary_probabilities(y, p)
    return collapsed


def apply_holm_to_registry(
    registry: pd.DataFrame,
    *,
    family_columns: Sequence[str] = ("RQ",),
) -> pd.DataFrame:
    """Fill adjusted p-values within prespecified families of completed tests."""
    if not family_columns:
        raise ValueError("at least one multiple-testing family column is required")
    validate_multiple_testing_registry(registry, allow_pending=True)
    _require_columns(registry, family_columns)
    corrected = registry.reset_index(drop=True).copy()
    completed_mask = corrected["raw_p"].notna() & (corrected["raw_p"].astype(str).str.strip() != "")
    completed = corrected.loc[completed_mask].copy()
    if completed.empty:
        return corrected
    completed["raw_p"] = pd.to_numeric(completed["raw_p"], errors="raise")
    grouped = completed.groupby(list(family_columns), sort=False, dropna=False)
    for _, indices in grouped.groups.items():
        corrected.loc[indices, "adjusted_p"] = holm_adjust(completed.loc[indices, "raw_p"])
    validate_multiple_testing_registry(corrected, allow_pending=True)
    return corrected


def validate_multiple_testing_registry(
    registry: pd.DataFrame, *, allow_pending: bool = True
) -> None:
    """Validate exact public registry schema and pending/completed row invariants."""
    if tuple(registry.columns) != MULTIPLE_TESTING_COLUMNS:
        raise ValueError(f"registry columns must exactly equal {MULTIPLE_TESTING_COLUMNS}")
    identity = ["RQ", "endpoint", "comparison", "test"]
    for column in identity:
        missing = registry[column].isna() | (registry[column].astype(str).str.strip() == "")
        if missing.any():
            raise ValueError(f"registry rows require {column}")
    if registry.duplicated(identity).any():
        raise ValueError("multiple-testing registry contains duplicate test identities")
    raw_present = registry["raw_p"].notna() & (registry["raw_p"].astype(str).str.strip() != "")
    adjusted_present = registry["adjusted_p"].notna() & (
        registry["adjusted_p"].astype(str).str.strip() != ""
    )
    if (adjusted_present & ~raw_present).any():
        raise ValueError("adjusted_p cannot be present when raw_p is pending")
    if not allow_pending and (~raw_present | ~adjusted_present).any():
        raise ValueError("completed registry cannot contain pending p-values")
    for column, mask in (("raw_p", raw_present), ("adjusted_p", adjusted_present)):
        values = pd.to_numeric(registry.loc[mask, column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"{column} values must be finite and lie in [0, 1]")
    completed = raw_present | adjusted_present
    if completed.any():
        for column in ("effect_size", "ci_low", "ci_high"):
            present = registry.loc[completed, column].notna() & (
                registry.loc[completed, column].astype(str).str.strip() != ""
            )
            if not present.all():
                raise ValueError(f"completed tests require {column}")
            values = pd.to_numeric(registry.loc[completed, column], errors="raise").to_numpy(
                dtype=float
            )
            if not np.isfinite(values).all():
                raise ValueError(f"{column} values must be finite")
        lows = pd.to_numeric(registry.loc[completed, "ci_low"], errors="raise").to_numpy()
        highs = pd.to_numeric(registry.loc[completed, "ci_high"], errors="raise").to_numpy()
        if np.any(lows > highs):
            raise ValueError("ci_low cannot exceed ci_high")
        for column in ("analysis_commit", "protocol_id"):
            missing = registry.loc[completed, column].isna() | (
                registry.loc[completed, column].astype(str).str.strip() == ""
            )
            if missing.any():
                raise ValueError(f"completed tests require {column}")


def write_multiple_testing_registry(registry: pd.DataFrame, path: Path) -> None:
    """Write a validated registry; callers remain responsible for provenance paths."""
    validate_multiple_testing_registry(registry, allow_pending=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    registry.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)


def validate_sensitivity_analysis_registry(registry: pd.DataFrame) -> None:
    """Validate prespecified sensitivity analyses without interpreting their outcomes."""
    if tuple(registry.columns) != SENSITIVITY_ANALYSIS_COLUMNS:
        raise ValueError(f"registry columns must exactly equal {SENSITIVITY_ANALYSIS_COLUMNS}")
    if registry.duplicated(["RQ", "analysis_id"]).any():
        raise ValueError("sensitivity-analysis registry contains duplicate analysis IDs")
    for column in (
        "RQ",
        "analysis_id",
        "endpoint",
        "primary_analysis",
        "sensitivity_analysis",
        "trigger",
        "status",
        "protocol_id",
    ):
        missing = registry[column].isna() | (registry[column].astype(str).str.strip() == "")
        if missing.any():
            raise ValueError(f"sensitivity-analysis rows require {column}")
    allowed_status = {"PLANNED", "READY", "COMPLETE", "BLOCKED"}
    statuses = set(registry["status"].dropna().astype(str))
    if not statuses.issubset(allowed_status):
        raise ValueError(f"sensitivity status must be one of {sorted(allowed_status)}")


def write_sensitivity_analysis_registry(registry: pd.DataFrame, path: Path) -> None:
    validate_sensitivity_analysis_registry(registry)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    registry.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)


def _validate_bootstrap_arguments(
    frame: pd.DataFrame, cluster: str, resamples: int, confidence: float
) -> None:
    if frame.empty:
        raise ValueError("bootstrap input is empty")
    if cluster not in frame.columns:
        raise ValueError(f"missing cluster column: {cluster}")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    if frame[cluster].isna().any():
        raise ValueError("cluster identifiers cannot be missing")
    if frame[cluster].nunique() < 2:
        raise ValueError("at least two clusters are required")


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")


def _percentile_bounds(draws: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(draws, [tail, 1.0 - tail])
    return float(lower), float(upper)


def _repository_sign_flip_p_value(
    task_level: pd.DataFrame,
    *,
    repository: str,
    permutations: int,
    seed: int,
) -> tuple[float, int]:
    grouped = [
        group["difference"].to_numpy(dtype=float)
        for _, group in task_level.groupby(repository, sort=True)
    ]
    observed = abs(float(task_level["difference"].mean()))
    repository_count = len(grouped)
    exact_count = 1 << repository_count
    if repository_count <= 20 and exact_count <= permutations:
        estimates = []
        for mask in range(exact_count):
            signed = [
                values * (1.0 if mask & (1 << idx) else -1.0)
                for idx, values in enumerate(grouped)
            ]
            estimates.append(abs(float(np.concatenate(signed).mean())))
        extreme = int(np.count_nonzero(np.asarray(estimates) >= observed - 1e-15))
        return extreme / exact_count, exact_count

    generator = np.random.default_rng(seed)
    extreme = 0
    for _ in range(permutations):
        signs = generator.choice(np.array([-1.0, 1.0]), size=repository_count)
        estimate = abs(
            float(
                np.concatenate(
                    [values * signs[idx] for idx, values in enumerate(grouped)]
                ).mean()
            )
        )
        extreme += int(estimate >= observed - 1e-15)
    return (extreme + 1) / (permutations + 1), permutations


def _finite_vector(values: Iterable[float], name: str) -> np.ndarray:
    vector = np.asarray(list(values), dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} values must be finite")
    return vector


def _compute_midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[start:stop] = 0.5 * (start + stop - 1)
        start = stop
    result = np.empty(values.size, dtype=float)
    result[order] = ranks + 1.0
    return result


def _fast_delong(predictions: np.ndarray, positive_count: int) -> tuple[np.ndarray, np.ndarray]:
    classifier_count, observation_count = predictions.shape
    negative_count = observation_count - positive_count
    positive = predictions[:, :positive_count]
    negative = predictions[:, positive_count:]
    tx = np.empty_like(positive, dtype=float)
    ty = np.empty_like(negative, dtype=float)
    tz = np.empty_like(predictions, dtype=float)
    for row in range(classifier_count):
        tx[row] = _compute_midrank(positive[row])
        ty[row] = _compute_midrank(negative[row])
        tz[row] = _compute_midrank(predictions[row])
    aucs = tz[:, :positive_count].sum(axis=1) / (positive_count * negative_count)
    aucs -= (positive_count + 1.0) / (2.0 * negative_count)
    v01 = (tz[:, :positive_count] - tx) / negative_count
    v10 = 1.0 - (tz[:, positive_count:] - ty) / positive_count
    sx = np.atleast_2d(np.cov(v01, bias=False))
    sy = np.atleast_2d(np.cov(v10, bias=False))
    covariance = sx / positive_count + sy / negative_count
    return aucs, covariance


def _validate_binary_probabilities(outcomes: np.ndarray, probabilities: np.ndarray) -> None:
    if outcomes.size == 0 or outcomes.shape != probabilities.shape:
        raise ValueError("outcomes and probabilities must have identical non-empty shape")
    if not set(np.unique(outcomes)).issubset({0, 1}) or len(np.unique(outcomes)) < 2:
        raise ValueError("calibration inference requires both binary outcome classes")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be finite and lie in [0, 1]")


def _calibration_parameters(outcomes: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    _validate_binary_probabilities(outcomes, probabilities)
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    logits = np.log(clipped) - np.log1p(-clipped)
    design = np.column_stack([np.ones(outcomes.size), logits])
    coefficients = np.zeros(2, dtype=float)
    for _ in range(100):
        linear = np.clip(design @ coefficients, -35.0, 35.0)
        fitted = 1.0 / (1.0 + np.exp(-linear))
        weights = np.clip(fitted * (1.0 - fitted), 1e-12, None)
        information = design.T @ (weights[:, None] * design)
        score = design.T @ (outcomes - fitted)
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError as exc:
            raise ValueError("calibration model information matrix is singular") from exc
        coefficients += step
        if np.max(np.abs(step)) < 1e-9:
            if not np.isfinite(coefficients).all() or np.max(np.abs(coefficients)) > 1e6:
                break
            return float(coefficients[0]), float(coefficients[1])
    raise ValueError("calibration intercept/slope model did not converge")
