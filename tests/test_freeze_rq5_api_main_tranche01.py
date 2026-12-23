from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "freeze_rq5_api_main_tranche01.py"
SPEC = importlib.util.spec_from_file_location("freeze_rq5_api_main_tranche01", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _inputs() -> tuple[dict, dict, dict, dict, dict, dict, dict]:
    cells = []
    for task in ("a-task", "b-task"):
        for family in MODULE.FAMILIES:
            for agent in MODULE.AGENTS:
                for condition in MODULE.CONDITIONS:
                    cells.append(
                        {
                            "run_id": f"{family}-{agent}-{condition}-{task}",
                            "instance_id": task,
                            "family": family,
                            "agent": agent,
                            "condition": condition,
                            "temperature": 0.0,
                            "replicate": 0,
                            "slice": "primary",
                        }
                    )
    cells.extend(
        {
            "run_id": f"robustness-{index}",
            "instance_id": "a-task",
            "family": "openai",
            "agent": "mini_swe_agent",
            "condition": "clean",
            "temperature": 0.2,
            "replicate": index,
            "slice": "decoding_sensitivity",
        }
        for index in range(864)
    )
    protocol = {
        "status": "FROZEN_READY_NOT_LAUNCHED_TEST_SEALED",
        "protocol_id": "protocol-v1",
        "total_cells": 912,
        "cells": cells,
    }
    authorization = {
        "protocol_sha256": "abc",
        "authorized_cells": 912,
        "execution_policy": "staged bounded tranches with acceptance audit before scaling",
    }
    smoke = {"status": "PASS", "families_passed": 4, "test_partition_accessed": False}
    accounting = {
        "dispositions": {
            "accepted_valid": 966,
            "governed_technical_exclusion": 43,
            "not_required_after_population_stopping_rule": 431,
        },
        "accepted_valid_detail": {"train": 585, "calibration": 238, "test": 143},
    }
    sealed = {
        "authorization_text": (
            "I authorize the one-time sealed TEST evaluation under the frozen TraceCalib-SE "
            "protocol."
        )
    }
    secret = {"passed": True, "finding_count": 0}
    budget = {"totals": {"reserved_budget_cny": 424.96}}
    return protocol, authorization, smoke, accounting, sealed, secret, budget


def test_freezes_first_balanced_task_without_execution() -> None:
    result = MODULE.freeze_tranche(*_inputs(), protocol_sha256="abc")

    assert result["status"] == "FROZEN_READY_NOT_LAUNCHED"
    assert result["instance_id"] == "a-task"
    assert result["cell_count"] == 24
    assert result["main_cells_executed_during_freeze"] == 0
    assert result["test_outcomes_read_during_freeze"] is False
    combinations = {
        (row["family"], row["agent"], row["condition"]) for row in result["cells"]
    }
    assert combinations == MODULE.EXPECTED_COMBINATIONS


def test_rejects_wrong_protocol_hash_authorization() -> None:
    inputs = _inputs()
    with pytest.raises(ValueError, match="does not bind"):
        MODULE.freeze_tranche(*inputs, protocol_sha256="different")


def test_rejects_failed_agentless_smoke() -> None:
    protocol, authorization, smoke, accounting, sealed, secret, budget = _inputs()
    smoke["status"] = "FAIL"
    with pytest.raises(ValueError, match="has not passed"):
        MODULE.freeze_tranche(
            protocol,
            authorization,
            smoke,
            accounting,
            sealed,
            secret,
            budget,
            protocol_sha256="abc",
        )
