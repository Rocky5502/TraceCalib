from __future__ import annotations

from pathlib import Path

from scripts.plan_partition_priority_tranche import (
    AGENT_IDS,
    CONDITIONS,
    MODEL_KEYS,
    select_partition_priority_tranche,
)


def _cells(instance: str) -> list[dict[str, object]]:
    return [
        {
            "run_id": f"{instance}-{model}-{agent}-{condition}",
            "instance_id": instance,
            "model_key": model,
            "agent_id": agent,
            "condition": condition,
            "seed": 20260825,
            "replicate_kind": "primary",
            "technical_feasibility": "feasible" if agent == "agentless" else "not_applicable",
        }
        for model in MODEL_KEYS
        for agent in AGENT_IDS
        for condition in CONDITIONS
    ]


def test_train_is_selected_before_calibration_without_outcome_inputs(tmp_path: Path) -> None:
    for instance in ("train-a", "train-b", "cal-a"):
        (tmp_path / f"{instance}.json").write_text("{}", encoding="utf-8")
    plan = {"cells": [*_cells("cal-a"), *_cells("train-a"), *_cells("train-b")]}
    tasks = {
        "tasks": [
            {"instance_id": "cal-a", "partition": "calibration"},
            {"instance_id": "train-a", "partition": "train"},
            {"instance_id": "train-b", "partition": "train"},
        ]
    }
    selected, metadata = select_partition_priority_tranche(
        plan,
        tasks,
        {"relationships": []},
        [{"tranche_selection": {"instance_ids": ["train-a"]}}],
        structure_root=tmp_path,
        task_count=2,
    )

    assert metadata["logical_task_ids"] == ["train-b", "cal-a"]
    assert metadata["partition_task_counts"] == {"train": 1, "calibration": 1, "test": 0}
    assert len(selected) == 36


def test_already_accepted_run_excludes_its_logical_task(tmp_path: Path) -> None:
    for instance in ("train-a", "train-b"):
        (tmp_path / f"{instance}.json").write_text("{}", encoding="utf-8")
    plan = {"cells": [*_cells("train-a"), *_cells("train-b")]}
    tasks = {
        "tasks": [
            {"instance_id": "train-a", "partition": "train"},
            {"instance_id": "train-b", "partition": "train"},
        ]
    }
    selected, metadata = select_partition_priority_tranche(
        plan,
        tasks,
        {"relationships": []},
        [],
        structure_root=tmp_path,
        task_count=1,
        accepted_run_ids={str(_cells("train-a")[0]["run_id"])},
    )

    assert metadata["logical_task_ids"] == ["train-b"]
    assert len(selected) == 18
