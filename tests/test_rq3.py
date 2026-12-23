from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
import pytest

from tracecalib.control.rq3 import CostVector, Partition, ResourceUsage
from tracecalib.evaluation.rq3 import (
    EvaluationAuthorization,
    evaluate_rq3,
    success_cost_frontier,
    write_rq3_outputs,
)
from tracecalib.evaluation.rq3_paired import compare_paired_budgets


def _frame() -> pd.DataFrame:
    rows = []
    policies = (
        ("trace-id", "tracecalib_stage_aware", "broaden_retrieval", 20.0),
        ("random-id", "random_matched_budget", "generic_retry", 21.0),
        ("more-id", "matched_more_compute", "more_compute", 19.0),
    )
    baseline_usage = ResourceUsage(input_tokens=100, output_tokens=20, tests=1, wall_seconds=10)
    for policy_id, policy_name, action, added_seconds in policies:
        for index in range(4):
            intervention_usage = ResourceUsage(
                input_tokens=110,
                output_tokens=25,
                tests=2,
                wall_seconds=10 + added_seconds,
                provider_cost_usd=0.1,
                local_gpu_seconds=added_seconds,
                local_cpu_seconds=2,
            )
            row = {
                "pair_id": f"pair-{index}",
                "policy_id": policy_id,
                "policy_name": policy_name,
                "partition": "test",
                "baseline_resolved": index == 0,
                "intervention_resolved": index
                <= (2 if policy_name == "tracecalib_stage_aware" else 1),
                "eligible": True,
                "invoked": True,
                "abstained": False,
                "action": action,
                "risk_score": (index + 1) / 5,
            }
            row.update({f"baseline_{key}": value for key, value in asdict(baseline_usage).items()})
            row.update(
                {f"intervention_{key}": value for key, value in asdict(intervention_usage).items()}
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _vector() -> CostVector:
    return CostVector(
        "balanced",
        input_token_weight=0.001,
        output_token_weight=0.002,
        test_weight=1.0,
        wall_second_weight=0.01,
        provider_usd_weight=1.0,
        local_gpu_second_weight=0.001,
        local_cpu_second_weight=0.001,
    )


def _authorization(opened: bool = True) -> EvaluationAuthorization:
    return EvaluationAuthorization(Partition.TEST, opened, "a" * 64)


def test_evaluate_rq3_produces_all_primary_outputs() -> None:
    result = evaluate_rq3(
        _frame(),
        cost_vectors=[_vector()],
        authorization=_authorization(),
        coverage_levels=(0.5, 1.0),
    )

    assert len(result.policy_summary) == 3
    assert set(result.policy_summary["added_tokens"]) == {15.0}
    assert len(result.frontier_area) == 1
    assert 0 <= result.frontier_area.iloc[0]["success_cost_area"] <= 1
    assert len(result.risk_coverage) == 6
    assert set(result.action_effectiveness["useful"]) == {1, 2}
    assert set(result.budget_audit["policy_name"]) == {
        "tracecalib_stage_aware",
        "random_matched_budget",
        "matched_more_compute",
    }


def test_sealed_test_evaluation_requires_explicit_unsealing() -> None:
    with pytest.raises(ValueError, match="sealed-test outcomes remain locked"):
        _authorization(opened=False)


def test_evaluation_rejects_decreasing_cumulative_cost() -> None:
    frame = _frame()
    frame.loc[0, "intervention_input_tokens"] = 99
    with pytest.raises(ValueError, match="below paired baseline"):
        evaluate_rq3(frame, cost_vectors=[_vector()], authorization=_authorization())


def test_frontier_uses_monotone_success_envelope() -> None:
    summary = pd.DataFrame(
        {
            "policy_id": ["a", "b", "c"],
            "policy_name": ["a", "b", "c"],
            "cost_vector": ["v", "v", "v"],
            "resolved_rate": [0.5, 0.4, 0.8],
            "mean_scalar_added_cost": [0.0, 1.0, 2.0],
        }
    )
    points, area = success_cost_frontier(summary)

    assert list(points["frontier_success_rate"]) == [0.5, 0.5, 0.8]
    assert list(points["is_pareto"]) == [True, False, True]
    assert area.iloc[0]["success_cost_area"] == pytest.approx(0.575)


def test_write_rq3_outputs_emits_hashed_machine_readable_tables(tmp_path) -> None:
    result = evaluate_rq3(_frame(), cost_vectors=[_vector()], authorization=_authorization())
    hashes = write_rq3_outputs(result, tmp_path)

    assert set(hashes) == {
        "selective_control",
        "success_cost_frontier",
        "success_cost_area",
        "risk_coverage",
        "action_effectiveness",
        "matched_budget_audit",
    }
    assert all(len(value) == 64 for value in hashes.values())
    assert (tmp_path / "success_cost_frontier.long.csv").is_file()


def _paired_panel() -> pd.DataFrame:
    frame = _frame()
    index = frame["pair_id"].str.extract(r"(\d+)")[0].astype(int)
    return frame.assign(
        source_run_id=frame["pair_id"], task_id=index.map(lambda i: f"task-{i}"),
        repository=index.map(lambda i: f"repo-{i // 2}"), prefix_sha256="a" * 64,
        budget_completion_tokens=512, execution_status="scored",
    )


def _compare(frame: pd.DataFrame) -> pd.DataFrame:
    return compare_paired_budgets(
        frame, budget_levels=(512,), frozen_source_run_ids=tuple(f"pair-{i}" for i in range(4)),
        cost_vector=_vector(), authorization=_authorization(), resamples=30,
    )


def test_conditional_rq3_intervals_hold_repositories_fixed_and_expose_weighting():
    panel = _paired_panel()
    panel["repository"] = panel["pair_id"].map(
        lambda source: "solo" if source == "pair-2" else "big"
    )
    result = _compare(panel).set_index("control").loc["random_matched_budget"]
    assert result["success_lift"] == 0.25
    assert result["equal_repository_success_lift"] == 0.5
    assert result["conditional_task_weighted_ci_low"] == 0.25
    assert result["conditional_task_weighted_ci_high"] == 0.25
    assert result["conditional_equal_repository_ci_low"] == 0.5
    assert json.loads(result["repository_success_effects_json"]) == [
        {"repository": "big", "tasks": 3, "success_lift": 0.0},
        {"repository": "solo", "tasks": 1, "success_lift": 1.0},
    ]


def test_paired_contrasts_exclude_infrastructure_and_flag_unmatched_compute() -> None:
    panel = _paired_panel()
    random = panel["policy_name"].eq("random_matched_budget")
    more = panel["policy_name"].eq("matched_more_compute")
    panel.loc[random & panel["pair_id"].eq("pair-0"), "execution_status"] = "infrastructure"
    panel.loc[more, "intervention_wall_seconds"] = 120.0
    results = _compare(panel).set_index("control")
    assert results.loc["random_matched_budget", "scored_pairs"] == 3
    assert results.loc["random_matched_budget", "success_lift"] == pytest.approx(1 / 3)
    assert results.loc["random_matched_budget", "status"] == "MATCHED"
    assert results.loc["random_matched_budget", "holm_p_value"] >= results.loc[
        "random_matched_budget", "p_value"
    ]
    assert results.loc["matched_more_compute", "status"] == "BUDGET_MISMATCH_DESCRIPTIVE_ONLY"
    assert pd.isna(results.loc["matched_more_compute", "holm_p_value"])


def test_paired_contrasts_require_the_frozen_panel_and_shared_prefix() -> None:
    panel = _paired_panel()
    with pytest.raises(ValueError, match="terminal panel"):
        _compare(panel.loc[panel["source_run_id"].ne("pair-0")])
    panel.loc[0, "prefix_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="same task, repository, and restored prefix"):
        _compare(panel)
