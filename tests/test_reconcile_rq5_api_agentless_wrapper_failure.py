from __future__ import annotations

import csv
import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "reconcile_rq5_api_agentless_wrapper_failure.py"
)
SPEC = importlib.util.spec_from_file_location("reconcile_rq5_api_agentless_wrapper_failure", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_reconciles_without_new_inference(tmp_path: Path) -> None:
    run_id = "run-1"
    cell = {
        "run_id": run_id,
        "instance_id": "task-1",
        "family": "anthropic",
        "model_id": "model-1",
        "agent": "agentless",
        "condition": "clean",
    }
    tranche = tmp_path / "tranche.json"
    tranche.write_text(json.dumps({"protocol_id": "p1", "cells": [cell]}), encoding="utf-8")
    core_dir = tmp_path / run_id / "core" / "core-run"
    core_dir.mkdir(parents=True)
    core_record = {
        "run_id": "core-run",
        "task_id": "task-1",
        "repository": "owner/repo",
        "repository_commit": "abc",
        "benchmark_version": "benchmark",
        "dataset_revision": "revision",
        "agent_id": "agentless",
        "agent_revision": "revision",
        "model_id": "local",
        "provider": "local",
        "deployment": "local",
        "condition": "clean",
        "seed": 1,
        "requested_at_utc": datetime.now(UTC).isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "status": "invalid_trace",
        "resolved": None,
    }
    (core_dir / "run_record.json").write_text(json.dumps(core_record), encoding="utf-8")
    (core_dir / "prediction.json").write_text(
        json.dumps([{"model_name_or_path": "local", "instance_id": "task-1", "model_patch": ""}]),
        encoding="utf-8",
    )
    ledger = tmp_path / "ledger.csv"
    with ledger.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["run_id", "status", "http_status", "estimated_charge_cny"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "run_id": run_id,
                "status": "INFRASTRUCTURE_FAILURE",
                "http_status": "405",
                "estimated_charge_cny": "0",
            }
        )
    result = MODULE.reconcile(run_id, tranche, tmp_path, ledger)
    assert result["status"] == "provider_failure"
    assert result["inference_calls_added"] == 0
    record = json.loads((tmp_path / run_id / "run_record.json").read_text(encoding="utf-8"))
    assert record["test_outcomes_read"] is False
    assert record["reconciliation"]["inference_calls_added"] == 0
