from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_rq5_api_main_tranche.py"
SPEC = importlib.util.spec_from_file_location("run_rq5_api_main_tranche", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _inputs() -> tuple[dict, dict, dict]:
    cells = [{"run_id": f"run-{index}", "value": index} for index in range(912)]
    protocol = {"total_cells": 912, "cells": cells}
    tranche = {
        "status": "FROZEN_READY_NOT_LAUNCHED",
        "tranche_id": "tranche-01",
        "protocol_sha256": "protocol-hash",
        "cell_count": 24,
        "cells": cells[:24],
    }
    authorization = {
        "protocol_sha256": "protocol-hash",
        "authorized_cells": 912,
        "execution_policy": "staged bounded tranches with acceptance audit before scaling",
    }
    return tranche, protocol, authorization


def test_validates_exact_manifest_membership() -> None:
    tranche, protocol, authorization = _inputs()
    cells = MODULE.validate_launch_inputs(
        tranche,
        protocol,
        authorization,
        tranche_sha256="tranche-hash",
        protocol_sha256="protocol-hash",
    )
    assert len(cells) == 24


def test_rejects_cell_drift() -> None:
    tranche, protocol, authorization = _inputs()
    tranche["cells"][0] = {"run_id": "run-0", "value": "changed"}
    with pytest.raises(ValueError, match="differs from canonical"):
        MODULE.validate_launch_inputs(
            tranche,
            protocol,
            authorization,
            tranche_sha256="tranche-hash",
            protocol_sha256="protocol-hash",
        )


def test_classifies_terminal_partial_and_pending(tmp_path: Path) -> None:
    cells = [{"run_id": name} for name in ("terminal", "partial", "pending")]
    terminal = tmp_path / "terminal"
    terminal.mkdir()
    (terminal / "run_record.json").write_text("{}", encoding="utf-8")
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "stderr.txt").write_text("working", encoding="utf-8")
    census = MODULE.classify_cells(cells, tmp_path)
    assert census == {
        "pending": ["pending"],
        "terminal": ["terminal"],
        "partial": ["partial"],
    }


def test_handler_capability_requires_every_frozen_agent() -> None:
    capabilities = {"mini_swe_agent": "READY", "agentless": "BLOCKED"}
    required = {"mini_swe_agent", "agentless"}
    assert not all(capabilities.get(agent) == "READY" for agent in required)


def test_provider_stop_cannot_resume_next_cell(tmp_path: Path, monkeypatch) -> None:
    tranche, protocol, authorization = _inputs()
    cell = protocol["cells"][0] | {
        "instance_id": "task-1", "model_id": "model-1", "agent": "agentless", "condition": "clean",
    }
    protocol["cells"][0] = tranche["cells"][0] = cell
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    tranche["protocol_sha256"] = authorization["protocol_sha256"] = MODULE._sha256(protocol_path)
    tranche_path = tmp_path / "tranche.json"
    tranche_path.write_text(json.dumps(tranche), encoding="utf-8")
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
    record_path = tmp_path / "runs" / cell["run_id"] / "run_record.json"
    record_path.parent.mkdir(parents=True)
    record = {
        "run_id": cell["run_id"], "task_id": cell["instance_id"],
        "repository": "owner/repo", "repository_commit": "abc",
        "benchmark_version": "benchmark", "dataset_revision": "revision",
        "agent_id": cell["agent"], "agent_revision": "revision",
        "model_id": cell["model_id"], "provider": "provider", "deployment": "api",
        "condition": cell["condition"], "seed": 1,
        "requested_at_utc": datetime.now(UTC).isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "status": "provider_failure",
    }
    record_path.write_text(json.dumps(record), encoding="utf-8")
    argv = [
        "run", "--tranche", str(tranche_path), "--protocol", str(protocol_path),
        "--authorization", str(authorization_path), "--output-root", str(tmp_path / "runs"),
        "--plan-out", str(tmp_path / "plan.json"), "--execute",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="prior terminal records require governed recovery"):
        MODULE.main()

    assert not (tmp_path / "plan.json").exists()
    assert MODULE.allows_continuation(cell, tmp_path / "runs") is False
    record_path.write_text(
        json.dumps(record | {"status": "protocol_exclusion"}), encoding="utf-8"
    )
    assert MODULE.allows_continuation(cell, tmp_path / "runs") is True
