"""RQ3 paired-policy accounting and selective-control metrics."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tracecalib.control.rq3 import CostVector, Partition, ResourceUsage

PAIR_KEY = "pair_id"
POLICY_KEYS = ("policy_id", "policy_name")
RESOURCE_FIELDS = tuple(asdict(ResourceUsage()).keys())
REQUIRED_PAIR_COLUMNS = {
    PAIR_KEY,
    *POLICY_KEYS,
    "partition",
    "baseline_resolved",
    "intervention_resolved",
    "eligible",
    "invoked",
    "abstained",
    "action",
    *{f"baseline_{field}" for field in RESOURCE_FIELDS},
    *{f"intervention_{field}" for field in RESOURCE_FIELDS},
}


@dataclass(frozen=True)
class EvaluationAuthorization:
    """Explicit guard required before any sealed-test outcome is summarized."""

    partition: Partition
    outcomes_unsealed: bool
    frozen_policy_manifest_sha256: str

    def __post_init__(self) -> None:
        digest = self.frozen_policy_manifest_sha256
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("frozen_policy_manifest_sha256 must be a lowercase SHA-256 digest")
        if self.partition is Partition.TEST and not self.outcomes_unsealed:
            raise ValueError("sealed-test outcomes remain locked")


@dataclass(frozen=True)
class RQ3Evaluation:
    policy_summary: pd.DataFrame
    frontier: pd.DataFrame
    frontier_area: pd.DataFrame
    risk_coverage: pd.DataFrame
    action_effectiveness: pd.DataFrame
    budget_audit: pd.DataFrame


def _bool_series(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if values.isna().any() or not set(values.unique()).issubset({True, False}):
        raise ValueError(f"{column} must contain non-missing booleans")
    return values.astype(bool)


def _validate_pairs(frame: pd.DataFrame, authorization: EvaluationAuthorization) -> pd.DataFrame:
    missing = REQUIRED_PAIR_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required RQ3 paired columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("RQ3 paired input is empty")
    if frame.duplicated([PAIR_KEY, "policy_id"]).any():
        raise ValueError("duplicate pair_id/policy_id rows")
    partitions = {Partition(str(value)) for value in frame["partition"].unique()}
    if partitions != {authorization.partition}:
        raise ValueError("evaluation authorization does not match input partition")
    boolean_columns = (
        "baseline_resolved",
        "intervention_resolved",
        "eligible",
        "invoked",
        "abstained",
    )
    for column in boolean_columns:
        _bool_series(frame, column)
    if (_bool_series(frame, "invoked") & ~_bool_series(frame, "eligible")).any():
        raise ValueError("an ineligible action cannot be invoked")
    if (_bool_series(frame, "abstained") & ~_bool_series(frame, "invoked")).any():
        raise ValueError("abstention must be recorded as an invoked action")
    for prefix in ("baseline_", "intervention_"):
        values = frame[[f"{prefix}{field}" for field in RESOURCE_FIELDS]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("resource accounting must be finite and non-negative")
    return add_cost_accounting(frame)


def add_cost_accounting(frame: pd.DataFrame) -> pd.DataFrame:
    """Add every prespecified resource delta and reject decreasing cumulative totals."""
    output = frame.copy()
    for field in RESOURCE_FIELDS:
        baseline = output[f"baseline_{field}"].astype(float)
        intervention = output[f"intervention_{field}"].astype(float)
        delta = intervention - baseline
        if (delta < -1e-9).any():
            raise ValueError(f"intervention cumulative {field} is below paired baseline")
        output[f"added_{field}"] = delta.clip(lower=0.0)
    output["added_tokens"] = output["added_input_tokens"] + output["added_output_tokens"]
    return output


def _score_rows(frame: pd.DataFrame, vector: CostVector) -> pd.Series:
    return (
        frame["added_input_tokens"] * vector.input_token_weight
        + frame["added_output_tokens"] * vector.output_token_weight
        + frame["added_tests"] * vector.test_weight
        + frame["added_wall_seconds"] * vector.wall_second_weight
        + frame["added_provider_cost_usd"] * vector.provider_usd_weight
        + frame["added_local_gpu_seconds"] * vector.local_gpu_second_weight
        + frame["added_local_cpu_seconds"] * vector.local_cpu_second_weight
    ).astype(float)


def summarize_policies(frame: pd.DataFrame, vectors: list[CostVector]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for vector in vectors:
        scored = frame.assign(scalar_added_cost=_score_rows(frame, vector))
        for (policy_id, policy_name), group in scored.groupby(list(POLICY_KEYS), sort=True):
            invoked = group["invoked"].astype(bool)
            rows.append(
                {
                    "policy_id": str(policy_id),
                    "policy_name": str(policy_name),
                    "cost_vector": vector.name,
                    "valid_pairs": int(len(group)),
                    "resolved_rate": float(group["intervention_resolved"].astype(bool).mean()),
                    "failure_rate": float((~group["intervention_resolved"].astype(bool)).mean()),
                    "abstention_rate": float(group["abstained"].astype(bool).mean()),
                    "intervention_rate": float(invoked.mean()),
                    "added_input_tokens": float(group["added_input_tokens"].mean()),
                    "added_output_tokens": float(group["added_output_tokens"].mean()),
                    "added_tokens": float(group["added_tokens"].mean()),
                    "added_tests": float(group["added_tests"].mean()),
                    "added_wall_seconds": float(group["added_wall_seconds"].mean()),
                    "added_provider_cost_usd": float(group["added_provider_cost_usd"].mean()),
                    "added_local_gpu_seconds": float(group["added_local_gpu_seconds"].mean()),
                    "added_local_cpu_seconds": float(group["added_local_cpu_seconds"].mean()),
                    "mean_scalar_added_cost": float(group["scalar_added_cost"].mean()),
                }
            )
    return pd.DataFrame(rows)


def success_cost_frontier(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "policy_id",
        "policy_name",
        "cost_vector",
        "resolved_rate",
        "mean_scalar_added_cost",
    }
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"missing frontier columns: {sorted(missing)}")
    points: list[pd.DataFrame] = []
    areas: list[dict[str, object]] = []
    for vector_name, group in summary.groupby("cost_vector", sort=True):
        ordered = group.sort_values(
            ["mean_scalar_added_cost", "resolved_rate", "policy_id"],
            ascending=[True, False, True],
            kind="stable",
        ).copy()
        costs = ordered["mean_scalar_added_cost"].to_numpy(dtype=float)
        successes = ordered["resolved_rate"].to_numpy(dtype=float)
        if not np.isfinite(costs).all() or np.any(costs < 0):
            raise ValueError("frontier costs must be finite and non-negative")
        if not np.isfinite(successes).all() or np.any((successes < 0) | (successes > 1)):
            raise ValueError("frontier success rates must lie in [0, 1]")
        envelope = np.maximum.accumulate(successes)
        prior = np.r_[-np.inf, envelope[:-1]]
        ordered["frontier_success_rate"] = envelope
        ordered["is_pareto"] = successes > prior
        span = float(costs.max() - costs.min()) if len(costs) else 0.0
        area = float(envelope[0]) if span == 0 else float(np.trapezoid(envelope, costs) / span)
        ordered["success_cost_area"] = area
        points.append(ordered)
        areas.append(
            {
                "cost_vector": str(vector_name),
                "success_cost_area": area,
                "cost_min": float(costs.min()),
                "cost_max": float(costs.max()),
                "policy_count": int(len(ordered)),
            }
        )
    return pd.concat(points, ignore_index=True), pd.DataFrame(areas)


def risk_coverage_curve(
    frame: pd.DataFrame, *, coverage_levels: tuple[float, ...] | None = None
) -> pd.DataFrame:
    required = {"policy_id", "policy_name", "risk_score", "intervention_resolved"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing risk-coverage columns: {sorted(missing)}")
    levels = coverage_levels or tuple(value / 20 for value in range(1, 21))
    if any(not 0 < value <= 1 for value in levels):
        raise ValueError("coverage levels must lie in (0, 1]")
    rows: list[dict[str, object]] = []
    for (policy_id, policy_name), group in frame.groupby(list(POLICY_KEYS), sort=True):
        ordered = group.sort_values(["risk_score", PAIR_KEY], kind="stable")
        scores = ordered["risk_score"].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("risk scores must lie in [0, 1]")
        outcomes = ordered["intervention_resolved"].astype(bool).to_numpy()
        for requested in levels:
            accepted_n = max(1, int(math.ceil(len(ordered) * requested)))
            accepted = outcomes[:accepted_n]
            rows.append(
                {
                    "policy_id": str(policy_id),
                    "policy_name": str(policy_name),
                    "requested_coverage": requested,
                    "coverage": accepted_n / len(ordered),
                    "accepted_n": accepted_n,
                    "selective_risk": float((~accepted).mean()),
                    "selective_success": float(accepted.mean()),
                    "risk_threshold": float(scores[accepted_n - 1]),
                }
            )
    return pd.DataFrame(rows)


def action_effectiveness(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    keys = [*POLICY_KEYS, "action"]
    for (policy_id, policy_name, action), group in frame.groupby(keys, sort=True):
        eligible = group["eligible"].astype(bool)
        invoked = group["invoked"].astype(bool)
        baseline = group["baseline_resolved"].astype(bool)
        intervention = group["intervention_resolved"].astype(bool)
        useful = invoked & ~baseline & intervention
        harmful = invoked & baseline & ~intervention
        rows.append(
            {
                "policy_id": str(policy_id),
                "policy_name": str(policy_name),
                "action": str(action),
                "eligible": int(eligible.sum()),
                "invoked": int(invoked.sum()),
                "useful": int(useful.sum()),
                "harmful": int(harmful.sum()),
                "precision": float(useful.sum() / invoked.sum()) if invoked.any() else math.nan,
                "paired_success_lift": float(
                    (intervention.astype(int) - baseline.astype(int))[eligible].mean()
                )
                if eligible.any()
                else math.nan,
                "mean_added_tokens": (
                    float(group.loc[invoked, "added_tokens"].mean()) if invoked.any() else 0.0
                ),
                "mean_added_tests": (
                    float(group.loc[invoked, "added_tests"].mean()) if invoked.any() else 0.0
                ),
                "mean_added_wall_seconds": float(group.loc[invoked, "added_wall_seconds"].mean())
                if invoked.any()
                else 0.0,
                "mean_added_provider_cost_usd": float(
                    group.loc[invoked, "added_provider_cost_usd"].mean()
                )
                if invoked.any()
                else 0.0,
                "mean_added_local_compute_seconds": float(
                    (
                        group.loc[invoked, "added_local_gpu_seconds"]
                        + group.loc[invoked, "added_local_cpu_seconds"]
                    ).mean()
                )
                if invoked.any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def matched_budget_audit(
    summary: pd.DataFrame,
    *,
    reference_policy: str = "tracecalib_stage_aware",
    relative_tolerance: float = 0.05,
) -> pd.DataFrame:
    if not 0 <= relative_tolerance < 1:
        raise ValueError("relative_tolerance must lie in [0, 1)")
    rows: list[dict[str, object]] = []
    for vector_name, group in summary.groupby("cost_vector", sort=True):
        references = group[group["policy_name"] == reference_policy]
        if len(references) != 1:
            raise ValueError(f"expected one {reference_policy} row for {vector_name}")
        reference_cost = float(references.iloc[0]["mean_scalar_added_cost"])
        denominator = max(abs(reference_cost), 1e-12)
        for row in group.itertuples(index=False):
            delta = float(row.mean_scalar_added_cost) - reference_cost
            relative = abs(delta) / denominator
            rows.append(
                {
                    "cost_vector": str(vector_name),
                    "policy_id": str(row.policy_id),
                    "policy_name": str(row.policy_name),
                    "reference_policy": reference_policy,
                    "reference_cost": reference_cost,
                    "policy_cost": float(row.mean_scalar_added_cost),
                    "absolute_delta": delta,
                    "relative_absolute_delta": relative,
                    "matched": bool(relative <= relative_tolerance),
                }
            )
    return pd.DataFrame(rows)


def evaluate_rq3(
    frame: pd.DataFrame,
    *,
    cost_vectors: list[CostVector],
    authorization: EvaluationAuthorization,
    coverage_levels: tuple[float, ...] | None = None,
) -> RQ3Evaluation:
    if not cost_vectors or len({vector.name for vector in cost_vectors}) != len(cost_vectors):
        raise ValueError("cost vectors must be non-empty and uniquely named")
    accounted = _validate_pairs(frame, authorization)
    summary = summarize_policies(accounted, cost_vectors)
    frontier, area = success_cost_frontier(summary)
    return RQ3Evaluation(
        policy_summary=summary,
        frontier=frontier,
        frontier_area=area,
        risk_coverage=risk_coverage_curve(accounted, coverage_levels=coverage_levels),
        action_effectiveness=action_effectiveness(accounted),
        budget_audit=matched_budget_audit(summary),
    )


def write_rq3_outputs(result: RQ3Evaluation, output_dir: str | Path) -> dict[str, str]:
    """Write all machine-readable RQ3 result tables with content hashes."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "selective_control": result.policy_summary,
        "success_cost_frontier": result.frontier,
        "success_cost_area": result.frontier_area,
        "risk_coverage": result.risk_coverage,
        "action_effectiveness": result.action_effectiveness,
        "matched_budget_audit": result.budget_audit,
    }
    hashes: dict[str, str] = {}
    for name, table in tables.items():
        path = output / f"{name}.long.csv"
        table.to_csv(path, index=False)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes
