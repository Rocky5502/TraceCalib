from __future__ import annotations

from scripts.plan_full_study import build_cells


def test_full_study_matrix_has_prespecified_1440_cells() -> None:
    task_ids = [f"repo__task-{index}" for index in range(100)]
    ambiguity = task_ids[:40]
    tasks = {
        "tasks": [{"instance_id": value} for value in task_ids],
        "condition_subsets": {
            "ambiguous_specification": ambiguity,
            "retrieval_degradation": ambiguity,
            "repeated_seeds": task_ids[40:70],
        },
    }
    conditions = {
        "status": "HUMAN_VALIDATED_FROZEN",
        "tasks": [{"instance_id": value} for value in ambiguity],
    }
    config = {
        "primary_local_models": ["qwen", "mistral", "gemma"],
        "agents": ["mini", "agentless"],
        "execution_seeds": {"primary": 1, "additional": [2, 3]},
    }

    cells = build_cells(config, tasks, conditions)

    assert len(cells) == 1440
    assert len({row["run_id"] for row in cells}) == 1440
    assert sum(row["condition"] == "clean" for row in cells) == 960
    assert sum(row["replicate_kind"] == "repeated_seed" for row in cells) == 360
    assert {row["model_key"] for row in cells} == {"qwen", "mistral", "gemma"}
