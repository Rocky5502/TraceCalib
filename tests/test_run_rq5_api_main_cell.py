from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_rq5_api_main_cell.py"
SPEC = importlib.util.spec_from_file_location("run_rq5_api_main_cell", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _cell(agent: str = "mini_swe_agent") -> dict:
    return {
        "run_id": f"run-{agent}",
        "instance_id": "task-1",
        "family": "deepseek",
        "model_id": "deepseek-flash",
        "agent": agent,
        "condition": "clean",
        "slice": "primary",
    }


def test_selects_exact_canonical_cell() -> None:
    cell = _cell()
    tranche = {"cells": [cell]}
    protocol = {"cells": [cell]}
    assert MODULE.select_cell(tranche, protocol, cell["run_id"]) == cell


def test_rejects_cell_drift() -> None:
    cell = _cell()
    changed = cell | {"condition": "retrieval_degradation"}
    with pytest.raises(ValueError, match="differs"):
        MODULE.select_cell({"cells": [changed]}, {"cells": [cell]}, cell["run_id"])


def test_builds_non_amending_execution_contract() -> None:
    cell = _cell()
    base = {
        "status": "FROZEN",
        "protocol_id": "old",
        "models": {"deepseek": "old"},
        "main_scope": {"instance_ids": [], "conditions": [], "agent": "mini_swe_agent"},
        "budget": {"hard_ceiling_cny": 424.96},
        "request_contract": {"max_tokens": 1024, "stream": False},
    }
    protocol = {
        "protocol_id": "main-v1",
        "models": {"deepseek": "deepseek-flash"},
        "accepted_returned_model_ids": {
            "deepseek": ["deepseek-flash", "DeepSeek-V4.1-Flash"]
        },
        "request_contract": {"max_tokens": 1024, "stream": False},
        "conditions": ["clean"],
        "cells": [cell],
    }
    result = MODULE.build_execution_contract(
        base,
        protocol,
        {"tranche_id": "t1", "protocol_sha256": "abc"},
    )
    assert result["protocol_id"] == "main-v1"
    assert result["models"]["deepseek"] == "deepseek-flash"
    assert result["derived_contract_is_scientific_amendment"] is False


def test_builds_separate_main_mini_command(tmp_path: Path) -> None:
    cell = _cell()
    command = MODULE.build_mini_command(
        tmp_path / "runner.py",
        cell,
        tmp_path / "contract.json",
        tmp_path / "output",
        tmp_path / "key.txt",
        tmp_path / "ledger.csv",
        repo_root=tmp_path,
        wsl_distro="Ubuntu-24.04",
    )
    assert command[:3] == ["wsl.exe", "-d", "Ubuntu-24.04"]
    assert command[command.index(".venv-agents-wsl/bin/python") + 1].endswith("runner.py")
    python_index = command.index(".venv-agents-wsl/bin/python")
    assert command[python_index + 2 : python_index + 4] == ["task-1", "deepseek"]
    assert command[command.index("--run-id") + 1] == cell["run_id"]
    assert command[command.index("--condition") + 1] == "clean"
    assert "--freeze" in command


def test_builds_separate_main_agentless_command(tmp_path: Path) -> None:
    cell = _cell("agentless")
    command = MODULE.build_agentless_command(
        tmp_path / "runner.py",
        tmp_path / "core.py",
        cell,
        tmp_path / "contract.json",
        tmp_path / "output",
        tmp_path / "key.txt",
        tmp_path / "ledger.csv",
        repo_root=tmp_path,
        wsl_distro="Ubuntu-24.04",
    )
    assert command[:3] == ["wsl.exe", "-d", "Ubuntu-24.04"]
    assert command[command.index("--instance-id") + 1] == "task-1"
    assert command[command.index("--core-runner") + 1].endswith("core.py")
    assert command[command.index("--run-id") + 1] == cell["run_id"]


def test_governed_protocol_exclusion_is_terminal(tmp_path: Path) -> None:
    record = tmp_path / "run_record.json"
    record.write_text(json.dumps({"status": "protocol_exclusion"}), encoding="utf-8")
    assert MODULE.governed_return_code(2, record) == 0
    record.write_text(json.dumps({"status": "invalid_trace"}), encoding="utf-8")
    assert MODULE.governed_return_code(2, record) == 2
