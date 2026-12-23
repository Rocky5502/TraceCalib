from __future__ import annotations

from scripts.build_api_protocol import validate


def fixture_payloads() -> tuple[dict, dict, dict, dict]:
    config = {
        "models": {"openai": "gpt-exact"},
        "subset": {
            "tasks": 1,
            "conditions": ["clean", "ambiguous_specification", "retrieval_degradation"],
            "total_trajectories": 3,
        },
        "budget": {"hard_ceiling_cny": 10.0},
    }
    tasks = {
        "tasks": [{"instance_id": "task-1", "partition": "test"}],
        "api_subset": {"instance_ids": ["task-1"]},
        "condition_subsets": {
            "ambiguous_specification": ["task-1"],
            "retrieval_degradation": ["task-1"],
        },
    }
    providers = {
        "candidate_endpoints": {
            "openai": {"model_id": "gpt-exact", "exact_id_available": True}
        }
    }
    budget = {
        "scope": {"total_trajectories": 3},
        "totals": {"reserved_budget_cny": 10.0},
    }
    return config, tasks, providers, budget


def test_validate_accepts_fully_paired_sealed_subset() -> None:
    assert validate(*fixture_payloads()) == []


def test_validate_rejects_non_test_task() -> None:
    config, tasks, providers, budget = fixture_payloads()
    tasks["tasks"][0]["partition"] = "train"
    assert "Every API task must remain in the sealed test partition" in validate(
        config, tasks, providers, budget
    )
