import json
from pathlib import Path

from scripts.audit_amendment04_prelaunch import audit


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_balanced_train_cal_t06_passes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    guard = tmp_path / "guard.py"
    guard.write_text("frozen", encoding="utf-8")
    protocol = tmp_path / "protocol.json"
    tasks = tmp_path / "tasks.json"
    conditions = tmp_path / "conditions.json"
    plan = tmp_path / "plan.json"
    structures = tmp_path / "structures"
    structures.mkdir()
    instances = [f"repo-{index}" for index in range(8)]
    for instance in instances:
        (structures / f"{instance}.json").write_text("{}", encoding="utf-8")
    _write(
        protocol,
        {
            "status": "FROZEN",
            "candidate_blockers": [],
            "agentless_staged_context_guard": {
                "comparison": "serialized_input_tokens <= 12000"
            },
            "implementation": {
                "guard": {
                    "path": "guard.py",
                    "sha256": __import__("hashlib").sha256(guard.read_bytes()).hexdigest(),
                }
            },
        },
    )
    _write(
        tasks,
        {"tasks": [{"instance_id": item, "partition": "train"} for item in instances]},
    )
    _write(conditions, {"status": "HUMAN_VALIDATED_FROZEN"})
    cells = [
        {
            "run_id": f"{instance}-{model}-{agent}-{condition}",
            "instance_id": instance,
            "model_key": model,
            "agent_id": agent,
            "condition": condition,
        }
        for instance in instances
        for model in ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
        for agent in ("mini_swe_agent", "agentless")
        for condition in ("clean", "ambiguous_specification", "retrieval_degradation")
    ]
    _write(
        plan,
        {
            "tranche_selection": {"requested_cells": 144},
            "inputs": {
                "tasks_sha256": __import__("hashlib").sha256(tasks.read_bytes()).hexdigest(),
                "conditions_sha256": __import__("hashlib")
                .sha256(conditions.read_bytes())
                .hexdigest(),
                "protocol_sha256": __import__("hashlib").sha256(protocol.read_bytes()).hexdigest(),
            },
            "cells": cells,
        },
    )

    result = audit(
        plan_path=plan,
        protocol_path=protocol,
        tasks_path=tasks,
        conditions_path=conditions,
        structure_root=structures,
    )
    assert result["status"] == "PASS"
    assert result["outcome_artifacts_loaded"] is False
