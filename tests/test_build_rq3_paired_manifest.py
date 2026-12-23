from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_rq3_paired_manifest import build, load_frozen_policies


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    plan = tmp_path / "plan.json"
    tasks = tmp_path / "tasks.json"
    policies = tmp_path / "rq3.yaml"
    protocol = tmp_path / "protocol.json"
    plan.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "run_id": "run-1",
                        "instance_id": "repo__task-1",
                        "agent_id": "agentless",
                        "model_key": "qwen",
                        "condition": "clean",
                        "seed": 1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    tasks.write_text(
        json.dumps({"tasks": [{"instance_id": "repo__task-1", "partition": "test"}]}),
        encoding="utf-8",
    )
    policies.write_text(
        "status: FROZEN\n"
        "frozen_policies:\n"
        "  - name: always_continue\n"
        "  - name: tracecalib_stage_aware\n"
        "    parameters: {risk_threshold: 0.6}\n"
        "    tuned_on_partitions: [train, calibration]\n"
        f"    calibration_artifact_sha256: {'a' * 64}\n",
        encoding="utf-8",
    )
    protocol.write_text(
        json.dumps(
            {"status": "FROZEN", "candidate_blockers": [], "freeze_id": "core-v1"}
        ),
        encoding="utf-8",
    )
    return plan, tasks, policies, protocol


def test_build_script_contract_produces_outcome_blind_pairs(tmp_path: Path) -> None:
    manifest = build(*_inputs(tmp_path))

    assert manifest["source_run_count"] == 1
    assert manifest["paired_cell_count"] == 2
    assert manifest["outcome_fields_used_for_planning"] == []
    assert manifest["sealed_test_outcomes_opened"] is False


def test_policy_loader_refuses_unfrozen_configuration(tmp_path: Path) -> None:
    path = tmp_path / "rq3.yaml"
    path.write_text("status: IMPLEMENTED_NOT_FROZEN\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be FROZEN"):
        load_frozen_policies(path)
