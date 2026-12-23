from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def replacement_run_id(source_run_id: str, replacement_instance_id: str) -> str:
    suffix = replacement_instance_id.replace("__", "-").replace("_", "-")
    return f"{source_run_id}-amendment-01-replacement-{suffix}"


def replacement_condition_row(
    *,
    replacement_instance_id: str,
    replacement_problem_statement: str,
    source_instance_id: str,
    condition: str,
    source_condition: dict[str, Any] | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "instance_id": replacement_instance_id,
        "clean_problem_sha256": _sha256_text(replacement_problem_statement),
        "protocol_amendment_reserve": True,
        "replaces_source_instance_id": source_instance_id,
        "replacement_condition": condition,
        "ambiguity_condition_not_authorized": True,
    }
    if condition == "retrieval_degradation":
        if source_condition is None or "retrieval_degradation" not in source_condition:
            raise ValueError(
                f"Source condition manifest lacks retrieval degradation for {source_instance_id}"
            )
        row["retrieval_degradation"] = source_condition["retrieval_degradation"]
    elif condition != "clean":
        raise ValueError(f"Unsupported replacement condition: {condition}")
    return row


def main() -> None:
    import pyarrow.parquet as parquet

    parser = argparse.ArgumentParser(
        description="Prepare an outcome-independent context-replacement screen candidate"
    )
    parser.add_argument("source_instance_id")
    parser.add_argument("replacement_instance_id")
    parser.add_argument(
        "--condition", choices=["clean", "retrieval_degradation"], required=True
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.json")
    )
    parser.add_argument(
        "--conditions",
        type=Path,
        default=Path("artifacts/study_condition_manifest.json"),
    )
    parser.add_argument(
        "--plan", type=Path, default=Path("artifacts/full_study_plan.json")
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/protocol_amendments/candidates"),
    )
    args = parser.parse_args()

    tasks = _load(args.tasks)
    conditions = _load(args.conditions)
    plan = _load(args.plan)
    source = next(
        row for row in tasks["tasks"] if row["instance_id"] == args.source_instance_id
    )
    columns = ["instance_id", "repo", "base_commit", "version", "difficulty", "problem_statement"]
    rows = parquet.read_table(args.dataset, columns=columns).to_pylist()
    replacement = next(
        row for row in rows if row["instance_id"] == args.replacement_instance_id
    )
    if replacement["repo"] != source["repo"]:
        raise ValueError("Replacement must preserve repository")
    if replacement["difficulty"] != source["difficulty"]:
        raise ValueError("Replacement must preserve difficulty stratum")

    replacement_task = {
        "instance_id": replacement["instance_id"],
        "repo": replacement["repo"],
        "base_commit": replacement["base_commit"],
        "version": replacement["version"],
        "difficulty": replacement["difficulty"],
        "partition": source["partition"],
        "protocol_amendment_reserve": True,
        "replaces_source_instance_id": source["instance_id"],
        "replacement_condition": args.condition,
    }
    amended_tasks = dict(tasks)
    amended_tasks["generated_at_utc"] = datetime.now(UTC).isoformat()
    amended_tasks["amendment_id"] = "swebench-core-v1.5-amendment-01"
    amended_tasks["base_task_count"] = len(tasks["tasks"])
    amended_tasks["tasks"] = [*tasks["tasks"], replacement_task]
    amended_tasks["task_count_including_reserve"] = len(amended_tasks["tasks"])

    source_condition = next(
        (
            row
            for row in conditions["tasks"]
            if row["instance_id"] == args.source_instance_id
        ),
        None,
    )
    replacement_condition = replacement_condition_row(
        replacement_instance_id=str(replacement["instance_id"]),
        replacement_problem_statement=str(replacement["problem_statement"]),
        source_instance_id=str(source["instance_id"]),
        condition=args.condition,
        source_condition=source_condition,
    )
    amended_conditions = dict(conditions)
    amended_conditions["generated_at_utc"] = datetime.now(UTC).isoformat()
    amended_conditions["amendment_id"] = "swebench-core-v1.5-amendment-01"
    amended_conditions["tasks"] = [*conditions["tasks"], replacement_condition]
    amended_conditions["task_count"] = len(amended_conditions["tasks"])

    source_cells = [
        cell
        for cell in plan["cells"]
        if cell["instance_id"] == args.source_instance_id
        and cell["agent_id"] == "agentless"
        and cell["condition"] == args.condition
        and cell["seed"] == 20260825
    ]
    if len(source_cells) != 3:
        raise ValueError(f"Expected three primary source cells; found {len(source_cells)}")
    candidate_cells = []
    for cell in source_cells:
        candidate = dict(cell)
        candidate["run_id"] = replacement_run_id(
            str(cell["run_id"]), args.replacement_instance_id
        )
        candidate["instance_id"] = args.replacement_instance_id
        candidate["state"] = "pending"
        candidate["protocol_replacement_for_run_id"] = cell["run_id"]
        candidate_cells.append(candidate)
    candidate_plan = {
        "schema_version": 1,
        "status": "TECHNICAL_PREFLIGHT_ONLY_NO_INFERENCE",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "requested_cells": len(candidate_cells),
        "cells": candidate_cells,
    }

    stem = args.replacement_instance_id.replace("__", "--")
    task_out = args.output_dir / f"{stem}.task_manifest.json"
    condition_out = args.output_dir / f"{stem}.condition_manifest.json"
    plan_out = args.output_dir / f"{stem}.screen_plan.json"
    _write(task_out, amended_tasks)
    _write(condition_out, amended_conditions)
    _write(plan_out, candidate_plan)
    print(
        json.dumps(
            {
                "replacement_instance_id": args.replacement_instance_id,
                "condition": args.condition,
                "screen_cells": len(candidate_cells),
                "tasks": str(task_out),
                "conditions": str(condition_out),
                "plan": str(plan_out),
            }
        )
    )


if __name__ == "__main__":
    main()
