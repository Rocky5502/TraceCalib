from __future__ import annotations

from pathlib import Path

from scripts.plan_balanced_tranche import AGENT_IDS, CONDITIONS, MODEL_KEYS, PRIMARY_SEED
from scripts.plan_progressive_balanced_tranche import select_progressive_balanced_tranche


def _cells(instance_id: str, *, blocked: bool = False) -> list[dict]:
    return [
        {
            "run_id": f"{instance_id}-{model}-{agent}-{condition}",
            "instance_id": instance_id,
            "model_key": model,
            "agent_id": agent,
            "condition": condition,
            "seed": PRIMARY_SEED,
            "replicate_kind": "primary",
            "technical_feasibility": (
                "infeasible_pending_deterministic_replacement"
                if blocked and agent == "agentless" and condition == "retrieval_degradation"
                else "feasible"
            ),
        }
        for model in MODEL_KEYS
        for agent in AGENT_IDS
        for condition in CONDITIONS
    ]


def test_selects_first_two_feasible_repository_distinct_tasks(tmp_path: Path) -> None:
    instances = ["old__1", "blocked__1", "repoa__1", "repoa__2", "repob__1"]
    for instance_id in instances:
        (tmp_path / f"{instance_id}.json").write_text("{}", encoding="utf-8")
    plan = {
        "status": "READY",
        "cells": [
            *_cells("old__1"),
            *_cells("blocked__1", blocked=True),
            *_cells("repoa__1"),
            *_cells("repoa__2"),
            *_cells("repob__1"),
        ],
    }
    prior = {"cells": [{"instance_id": "old__1"}]}

    output, selected = select_progressive_balanced_tranche(
        plan, prior_audit=prior, structure_root=tmp_path
    )

    assert len(selected) == 36
    assert output["tranche_id"] == "balanced-progressive-36"
    assert output["tranche_selection"]["kind"] == "balanced_progressive_36"
    assert output["tranche_selection"]["instance_ids"] == ["repoa__1", "repob__1"]
    assert output["tranche_selection"]["per_model_agent_condition"] == 2
    assert len({(cell["model_key"], cell["agent_id"]) for cell in selected}) == 6
    assert {cell["condition"] for cell in selected} == set(CONDITIONS)
    assert all(
        cell["technical_feasibility"] != "infeasible_pending_deterministic_replacement"
        for cell in selected
    )


def test_supports_explicit_seventy_two_cell_identity(tmp_path: Path) -> None:
    instances = [f"repo{index}__1" for index in range(4)]
    for instance_id in instances:
        (tmp_path / f"{instance_id}.json").write_text("{}", encoding="utf-8")

    output, selected = select_progressive_balanced_tranche(
        {"status": "READY", "cells": [cell for item in instances for cell in _cells(item)]},
        prior_audit={"cells": []},
        structure_root=tmp_path,
        task_count=4,
        tranche_id="swebench-core-v1.5-amendment-02-progressive-72",
        tranche_kind="balanced_progressive_72",
    )

    assert len(selected) == 72
    assert output["tranche_id"] == "swebench-core-v1.5-amendment-02-progressive-72"
    assert output["tranche_selection"]["kind"] == "balanced_progressive_72"


def test_excludes_instances_from_multiple_prior_audits(tmp_path: Path) -> None:
    instances = ["old-a__1", "old-b__1", "new-a__1", "new-b__1"]
    for instance_id in instances:
        (tmp_path / f"{instance_id}.json").write_text("{}", encoding="utf-8")

    output, selected = select_progressive_balanced_tranche(
        {"status": "READY", "cells": [cell for item in instances for cell in _cells(item)]},
        prior_audit=[
            {"cells": [{"instance_id": "old-a__1"}]},
            {"cells": [{"instance_id": "old-b__1"}]},
        ],
        structure_root=tmp_path,
    )

    assert len(selected) == 36
    assert output["tranche_selection"]["instance_ids"] == ["new-a__1", "new-b__1"]


def test_partition_priority_is_applied_without_outcome_selection(tmp_path: Path) -> None:
    instances = ["test-repo__1", "cal-repo__1", "train-repo__1"]
    for instance_id in instances:
        (tmp_path / f"{instance_id}.json").write_text("{}", encoding="utf-8")
    manifest = {
        "tasks": [
            {"instance_id": "test-repo__1", "partition": "test"},
            {"instance_id": "cal-repo__1", "partition": "calibration"},
            {"instance_id": "train-repo__1", "partition": "train"},
        ]
    }
    output, _ = select_progressive_balanced_tranche(
        {"status": "READY", "cells": [cell for item in instances for cell in _cells(item)]},
        prior_audit={"cells": []},
        structure_root=tmp_path,
        task_count=2,
        task_manifest=manifest,
        partition_priority=("train", "calibration", "test"),
    )

    assert output["tranche_selection"]["instance_ids"] == [
        "train-repo__1",
        "cal-repo__1",
    ]
    assert output["tranche_selection"]["partitions"] == {
        "calibration": 1,
        "train": 1,
    }
