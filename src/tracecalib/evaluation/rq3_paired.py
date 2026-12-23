"""Matched-budget contrasts after a complete prospective RQ3 panel terminates."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tracecalib.control.rq3 import CostVector, PolicyName
from tracecalib.evaluation.rq3 import EvaluationAuthorization, _score_rows, _validate_pairs
from tracecalib.evaluation.statistics import holm_adjust, paired_task_comparison

STAGE = PolicyName.TRACECALIB_STAGE_AWARE.value
CONTROLS = (PolicyName.RANDOM_MATCHED_BUDGET.value, PolicyName.MATCHED_MORE_COMPUTE.value)
TERMINAL = {"scored", "invalid_action_unchanged_scored", "infrastructure", "unsettled_usage"}
SCORED = {"scored", "invalid_action_unchanged_scored"}
IDENTITY = ["repository", "task_id", "source_run_id", "prefix_sha256"]


def _conditional_success(accounted: pd.DataFrame, control: str, seed: int, resamples: int) -> dict:
    paired = accounted.pivot(
        index=["repository", "task_id", "source_run_id"],
        columns="policy_name",
        values="resolved_indicator",
    )
    task_differences = (paired[STAGE] - paired[control]).groupby(level=[0, 1]).mean()
    rng = np.random.default_rng(seed)
    repository_effects = []
    draws = []
    counts = []
    for repo, effects in task_differences.groupby(level=0, sort=True):
        values = effects.to_numpy()
        count = len(values)
        repository_effects.append({
            "repository": str(repo), "tasks": count, "success_lift": float(values.mean()),
        })
        draws.append(rng.choice(values, size=(resamples, count), replace=True).mean(axis=1))
        counts.append(count)
    simulation = np.stack(draws, axis=1)
    task_weighted = np.average(simulation, axis=1, weights=counts)
    equal_repository = simulation.mean(axis=1)
    return {
        "repository_success_effects_json": json.dumps(repository_effects, sort_keys=True),
        "conditional_task_weighted_ci_low": float(np.quantile(task_weighted, 0.025)),
        "conditional_task_weighted_ci_high": float(np.quantile(task_weighted, 0.975)),
        "equal_repository_success_lift": float(np.mean([
            effect["success_lift"] for effect in repository_effects
        ])),
        "conditional_equal_repository_ci_low": float(np.quantile(equal_repository, 0.025)),
        "conditional_equal_repository_ci_high": float(np.quantile(equal_repository, 0.975)),
    }


def compare_paired_budgets(
    frame: pd.DataFrame,
    *,
    budget_levels: tuple[int, ...],
    frozen_source_run_ids: tuple[str, ...],
    cost_vector: CostVector,
    authorization: EvaluationAuthorization,
    tolerance: float = 0.05,
    seed: int = 20261004,
    resamples: int = 2000,
) -> pd.DataFrame:
    """Keep the full Holm family and estimate effects only on matched, valid pairs."""
    required = {
        *IDENTITY, "policy_name", "partition", "budget_completion_tokens", "execution_status"
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"missing paired budget fields: {missing}")
    if (
        not budget_levels
        or any(type(level) is not int or level <= 0 for level in budget_levels)
        or len(set(budget_levels)) != len(budget_levels)
    ):
        raise ValueError("provide unique frozen nonzero budget levels")
    if not 0 <= tolerance < 1:
        raise ValueError("budget tolerance must lie in [0, 1)")
    frozen_ids = set(frozen_source_run_ids)
    if not frozen_ids or "" in frozen_ids or len(frozen_ids) != len(frozen_source_run_ids):
        raise ValueError("provide unique frozen source run IDs")
    policies = [STAGE, *CONTROLS]
    panel = frame.loc[
        frame["policy_name"].isin(policies) & frame["budget_completion_tokens"].ne(0)
    ].copy()
    if (
        panel.empty
        or panel[list(required)].isna().any().any()
        or not panel["execution_status"].isin(TERMINAL).all()
        or set(panel["partition"].astype(str)) != {authorization.partition.value}
        or set(panel["budget_completion_tokens"]) != set(budget_levels)
        or set(panel["source_run_id"]) != frozen_ids
    ):
        raise ValueError("comparisons require a terminal panel on the authorized frozen budgets")
    grouped = panel.groupby("source_run_id", sort=False)
    if (grouped[IDENTITY].nunique() != 1).any().any():
        raise ValueError("paired arms must share the same task, repository, and restored prefix")
    cell_keys = ["budget_completion_tokens", "source_run_id", "policy_name"]
    if panel.duplicated(cell_keys).any() or len(panel) != (
        len(budget_levels) * len(policies) * grouped.ngroups
    ):
        raise ValueError("paired budget panel is missing a planned arm or contains a duplicate")

    records = []
    for budget in sorted(budget_levels):
        group = panel.loc[panel["budget_completion_tokens"].eq(budget)]
        for control in CONTROLS:
            scored = group.loc[
                group["policy_name"].isin((STAGE, control))
                & group["execution_status"].isin(SCORED)
            ]
            complete = scored.groupby("source_run_id").size().loc[lambda size: size.eq(2)].index
            pairs = scored.loc[scored["source_run_id"].isin(complete)]
            result = {
                "budget_completion_tokens": budget,
                "control": control,
                "planned_pairs": grouped.ngroups,
                "scored_pairs": len(complete),
                "unavailable_pairs": grouped.ngroups - len(complete),
                "status": "INSUFFICIENT_PAIRED_REPOSITORIES",
                "p_value": None,
                "holm_p_value": None,
            }
            if not pairs.empty:
                accounted = _validate_pairs(pairs, authorization)
                baseline_cols = [name for name in accounted.columns if name.startswith("baseline_")]
                if (accounted.groupby("source_run_id")[baseline_cols].nunique() != 1).any().any():
                    raise ValueError("paired arms do not share the same baseline")
                accounted["scalar_cost"] = _score_rows(accounted, cost_vector)
                accounted["resolved_indicator"] = accounted["intervention_resolved"].astype(int)
                costs = accounted.groupby("policy_name")["scalar_cost"].mean()
                reference = float(costs[STAGE])
                control_cost = float(costs[control])
                matched = abs(reference - control_cost) <= tolerance * reference
                result.update(
                    stage_mean_cost=reference, control_mean_cost=control_cost,
                    budget_matched=matched,
                )
                if accounted["repository"].nunique() >= 2:
                    args = dict(
                        baseline=control, treatment=STAGE, seed_column="source_run_id",
                        condition="policy_name", seed=seed, resamples=resamples,
                    )
                    success = paired_task_comparison(
                        accounted, value="resolved_indicator", **args
                    )
                    cost = paired_task_comparison(accounted, value="scalar_cost", **args)
                    result.update(
                        status="MATCHED" if matched else "BUDGET_MISMATCH_DESCRIPTIVE_ONLY",
                        success_lift=success.estimate,
                        success_lift_ci_low=success.lower,
                        success_lift_ci_high=success.upper,
                        p_value=success.p_value if matched else None,
                        cost_delta=cost.estimate,
                        cost_delta_ci_low=cost.lower,
                        cost_delta_ci_high=cost.upper,
                        repository_count=success.repository_count,
                    )
                    result.update(_conditional_success(accounted, control, seed, resamples))
            records.append(result)

    comparisons = pd.DataFrame(records)
    # Unavailable comparisons keep their slot in the prespecified family without a reported p.
    usable = comparisons["p_value"].notna()
    adjusted = holm_adjust(comparisons["p_value"].where(usable, 1.0).astype(float))
    comparisons["holm_p_value"] = pd.Series(adjusted, index=comparisons.index).where(usable)
    return comparisons
