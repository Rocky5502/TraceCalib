from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_rq5_api_main_tranche.py"
SPEC = importlib.util.spec_from_file_location("audit_rq5_api_main_tranche", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _cell() -> dict:
    return {
        "run_id": "run-1",
        "instance_id": "task-1",
        "family": "openai",
        "model_id": "model-1",
        "agent": "mini_swe_agent",
        "condition": "clean",
    }


def _write_valid_run(root: Path) -> None:
    run_dir = root / "run-1"
    run_dir.mkdir(parents=True)
    record = {
        "run_id": "run-1",
        "task_id": "task-1",
        "repository": "owner/repo",
        "repository_commit": "abc",
        "benchmark_version": "benchmark",
        "dataset_revision": "revision",
        "agent_id": "mini_swe_agent",
        "agent_revision": "revision",
        "model_id": "model-1",
        "provider": "provider",
        "deployment": "api",
        "condition": "clean",
        "seed": 1,
        "requested_at_utc": datetime.now(UTC).isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "status": "completed_valid_agent_failure",
        "resolved": False,
    }
    (run_dir / "run_record.json").write_text(json.dumps(record), encoding="utf-8")
    events = []
    for index, checkpoint in enumerate((0.25, 0.5, 0.75, 1.0)):
        events.append(
            {
                "run_id": "run-1",
                "step_id": index,
                "progress": checkpoint,
                "stage": "other",
                "event_type": "uncertainty_probe",
                "agent_id": "mini_swe_agent",
                "model_id": "model-1",
                "provider": "provider",
                "task_id": "task-1",
                "uncertainty": {"verbal_confidence": 0.5},
            }
        )
    (run_dir / "normalized_trace.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    (run_dir / "prediction.json").write_text("[]", encoding="utf-8")


def test_terminal_valid_run_passes(tmp_path: Path) -> None:
    _write_valid_run(tmp_path)
    tranche = {"tranche_id": "t1", "protocol_sha256": "abc", "cell_count": 1, "cells": [_cell()]}
    protocol = {"accepted_returned_model_ids": {"openai": ["model-1"]}}
    ledger = [
        {
            "run_id": "run-1",
            "status": "VALID",
            "returned_model": "model-1",
            "input_tokens": "10",
            "output_tokens": "2",
            "latency_seconds": "1.0",
            "estimated_charge_cny": "0.1",
        }
    ]
    result = MODULE.audit(tranche, protocol, tmp_path, ledger, {"passed": True, "finding_count": 0})
    assert result["status"] == "PASS"
    assert result["valid"] == 1


def test_pending_run_fails_scaling(tmp_path: Path) -> None:
    tranche = {"tranche_id": "t1", "protocol_sha256": "abc", "cell_count": 1, "cells": [_cell()]}
    result = MODULE.audit(
        tranche,
        {"accepted_returned_model_ids": {}},
        tmp_path,
        [],
        {"passed": True, "finding_count": 0},
    )
    assert result["status"] == "FAIL_STOP_SCALING"
    assert result["pending"] == 1


def test_governed_protocol_exclusion_is_terminal_and_not_agent_failure(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    run_dir.mkdir()
    record = {
        "run_id": "run-1",
        "task_id": "task-1",
        "repository": "owner/repo",
        "repository_commit": "abc",
        "benchmark_version": "benchmark",
        "dataset_revision": "revision",
        "agent_id": "mini_swe_agent",
        "agent_revision": "revision",
        "model_id": "model-1",
        "provider": "provider",
        "deployment": "api",
        "condition": "clean",
        "seed": 1,
        "requested_at_utc": datetime.now(UTC).isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "status": "protocol_exclusion",
        "resolved": None,
        "infrastructure_reason": "frozen context guard",
    }
    (run_dir / "run_record.json").write_text(json.dumps(record), encoding="utf-8")
    tranche = {"tranche_id": "t1", "protocol_sha256": "abc", "cell_count": 1, "cells": [_cell()]}
    result = MODULE.audit(
        tranche,
        {"accepted_returned_model_ids": {}},
        tmp_path,
        [],
        {"passed": True, "finding_count": 0},
    )
    assert result["status"] == "PASS"
    assert result["valid"] == 0
    assert result["governed_exclusions"] == 1
