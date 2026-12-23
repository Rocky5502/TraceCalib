from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

INSTANCE_ID = re.compile(r"^[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+$")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def build_cells(
    config: dict[str, Any],
    tasks: dict[str, Any],
    conditions: dict[str, Any],
) -> list[dict[str, Any]]:
    task_ids = [str(row["instance_id"]) for row in tasks["tasks"]]
    if len(task_ids) != 100 or len(task_ids) != len(set(task_ids)):
        raise ValueError("Full study requires 100 unique task ids")
    if any(not INSTANCE_ID.fullmatch(value) for value in task_ids):
        raise ValueError("Full study contains an unsafe instance id")
    task_set = set(task_ids)
    subsets = tasks["condition_subsets"]
    ambiguity_ids = [str(value) for value in subsets["ambiguous_specification"]]
    retrieval_ids = [str(value) for value in subsets["retrieval_degradation"]]
    repeated_ids = [str(value) for value in subsets["repeated_seeds"]]
    for name, values, expected in (
        ("ambiguous_specification", ambiguity_ids, 40),
        ("retrieval_degradation", retrieval_ids, 40),
        ("repeated_seeds", repeated_ids, 30),
    ):
        if len(values) != expected or len(values) != len(set(values)):
            raise ValueError(f"{name} subset must contain {expected} unique tasks")
        if not set(values).issubset(task_set):
            raise ValueError(f"{name} subset contains a task outside the study")

    condition_ids = {str(row["instance_id"]) for row in conditions["tasks"]}
    if conditions.get("status") != "HUMAN_VALIDATED_FROZEN":
        raise ValueError("Study condition manifest is not HUMAN_VALIDATED_FROZEN")
    if condition_ids != set(ambiguity_ids):
        raise ValueError("Frozen ambiguity approvals do not match the selected subset")

    models = [str(value) for value in config["primary_local_models"]]
    agents = [str(value) for value in config["agents"]]
    primary_seed = int(config["execution_seeds"]["primary"])
    additional_seeds = [int(value) for value in config["execution_seeds"]["additional"]]
    if len(additional_seeds) != 2 or primary_seed in additional_seeds:
        raise ValueError("Study requires two unique additional seeds")

    specifications = [
        ("primary", "clean", task_ids, [primary_seed]),
        ("primary", "ambiguous_specification", ambiguity_ids, [primary_seed]),
        ("primary", "retrieval_degradation", retrieval_ids, [primary_seed]),
        ("repeated_seed", "clean", repeated_ids, additional_seeds),
    ]
    cells: list[dict[str, Any]] = []
    for replicate_kind, condition, instances, seeds in specifications:
        for model_key in models:
            for agent_id in agents:
                for seed in seeds:
                    for instance_id in instances:
                        run_id = "study-" + "-".join(
                            (
                                _slug(model_key),
                                _slug(agent_id),
                                _slug(condition),
                                f"seed-{seed}",
                                _slug(instance_id),
                            )
                        )
                        cells.append(
                            {
                                "run_id": run_id,
                                "instance_id": instance_id,
                                "agent_id": agent_id,
                                "model_key": model_key,
                                "condition": condition,
                                "seed": seed,
                                "replicate_kind": replicate_kind,
                            }
                        )
    if len(cells) != 1440 or len({row["run_id"] for row in cells}) != len(cells):
        raise ValueError("Full study matrix must contain 1,440 unique runs")
    return cells


def cell_state(cell: dict[str, Any], output_root: Path) -> str:
    run_dir = output_root / str(cell["run_id"])
    if (run_dir / "evaluation" / "summary.json").is_file():
        return "evaluated"
    if (run_dir / "run_record.json").is_file() and (run_dir / "prediction.json").is_file():
        return "awaiting_evaluation"
    if run_dir.exists():
        return "partial"
    return "pending"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the frozen full local-study run plan")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/study.yaml")
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.json")
    )
    parser.add_argument(
        "--conditions", type=Path, default=Path("artifacts/study_condition_manifest.json")
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("artifacts/protocol_freeze.candidate.json")
    )
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/full_study_plan.candidate.json")
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tasks = _load_json(args.tasks)
    conditions = _load_json(args.conditions)
    protocol = _load_json(args.protocol)
    cells = build_cells(config, tasks, conditions)
    rows = [cell | {"state": cell_state(cell, args.output_root)} for cell in cells]
    state_counts = {
        state: sum(row["state"] == state for row in rows)
        for state in ("pending", "partial", "awaiting_evaluation", "evaluated")
    }
    blockers = list(protocol.get("candidate_blockers") or [])
    plan = {
        "schema_version": 1,
        "status": "READY" if not blockers else "BLOCKED_PROTOCOL_NOT_FROZEN",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "requested_cells": len(rows),
        "states": state_counts,
        "execution_seeds": config["execution_seeds"],
        "matrix_counts": {
            "clean_primary": 600,
            "ambiguous_specification": 240,
            "retrieval_degradation": 240,
            "additional_seed_runs": 360,
        },
        "protocol_blockers": blockers,
        "inputs": {
            "config_sha256": _sha256(args.config),
            "tasks_sha256": _sha256(args.tasks),
            "conditions_sha256": _sha256(args.conditions),
            "protocol_sha256": _sha256(args.protocol),
        },
        "cells": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Plan: {args.out} ({len(rows)} cells; {state_counts}; status={plan['status']})")


if __name__ == "__main__":
    main()
