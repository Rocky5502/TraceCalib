from __future__ import annotations

from pathlib import Path

import pytest

from scripts.plan_balanced_tranche import (
    AGENT_IDS,
    CONDITIONS,
    MODEL_KEYS,
    PRIMARY_SEED,
    select_balanced_tranche,
)


def _plan(instance_id: str = "repo__issue-1") -> dict:
    cells = [
        {
            "run_id": f"{model}-{agent}-{condition}",
            "instance_id": instance_id,
            "agent_id": agent,
            "model_key": model,
            "condition": condition,
            "seed": PRIMARY_SEED,
            "replicate_kind": "primary",
        }
        for model in MODEL_KEYS
        for agent in AGENT_IDS
        for condition in CONDITIONS
    ]
    return {"status": "READY", "cells": [{"run_id": "unrelated"}] + cells}


def test_balanced_tranche_covers_all_pairs_and_conditions(tmp_path: Path) -> None:
    (tmp_path / "repo__issue-1.json").write_text("{}", encoding="utf-8")

    output, selected = select_balanced_tranche(_plan(), "repo__issue-1", tmp_path)

    assert len(selected) == 18
    assert output["cells"][:18] == selected
    assert len({(cell["model_key"], cell["agent_id"]) for cell in selected}) == 6
    assert {cell["condition"] for cell in selected} == set(CONDITIONS)
    assert output["tranche_selection"]["selection_is_outcome_blind"] is True


def test_balanced_tranche_requires_agentless_structure(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Missing prepared Agentless structure"):
        select_balanced_tranche(_plan(), "repo__issue-1", tmp_path)
