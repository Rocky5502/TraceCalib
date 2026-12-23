"""Freeze an outcome-blind balanced tranche with TRAIN then CALIBRATION priority."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODEL_KEYS = ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
AGENT_IDS = ("mini_swe_agent", "agentless")
CONDITIONS = ("clean", "ambiguous_specification", "retrieval_degradation")
PRIMARY_SEED = 20260825
PARTITION_PRIORITY = ("train", "calibration", "test")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_partition_priority_tranche(
    plan: dict[str, Any],
    tasks: dict[str, Any],
    replacements: dict[str, Any],
    prior_plans: list[dict[str, Any]],
    *,
    structure_root: Path,
    task_count: int,
    accepted_run_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected = {
        (model, agent, condition)
        for model in MODEL_KEYS
        for agent in AGENT_IDS
        for condition in CONDITIONS
    }
    replacement_logical = {
        str(row["replacement_run_id"]): str(row["original_instance"])
        for row in replacements.get("relationships") or []
    }
    task_rows = list(tasks.get("tasks") or [])
    task_partition = {
        str(row["instance_id"]): str(row["partition"]) for row in task_rows
    }
    task_order = [str(row["instance_id"]) for row in task_rows]
    prior_logical_tasks = {
        str(instance_id)
        for prior in prior_plans
        for instance_id in (prior.get("tranche_selection") or {}).get("instance_ids", [])
    }
    by_run = {str(row["run_id"]): row for row in plan.get("cells") or []}
    accepted_logical_tasks = {
        replacement_logical.get(run_id, str(by_run[run_id]["instance_id"]))
        for run_id in (accepted_run_ids or set())
        if run_id in by_run
    }
    prior_logical_tasks.update(accepted_logical_tasks)
    grouped: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for cell in plan.get("cells") or []:
        if int(cell.get("seed", -1)) != PRIMARY_SEED or str(
            cell.get("replicate_kind")
        ) != "primary":
            continue
        logical = replacement_logical.get(str(cell["run_id"]), str(cell["instance_id"]))
        key = (str(cell["model_key"]), str(cell["agent_id"]), str(cell["condition"]))
        if key in grouped.setdefault(logical, {}):
            raise ValueError(f"Duplicate logical task stratum: {logical}/{key}")
        grouped[logical][key] = cell

    selected_tasks: list[str] = []
    selected: list[dict[str, Any]] = []
    partition_counts = {partition: 0 for partition in PARTITION_PRIORITY}
    for partition in PARTITION_PRIORITY:
        for logical in task_order:
            if task_partition[logical] != partition or logical in prior_logical_tasks:
                continue
            by_key = grouped.get(logical) or {}
            if set(by_key) != expected:
                continue
            agentless_physical = {
                str(cell["instance_id"])
                for key, cell in by_key.items()
                if key[1] == "agentless"
            }
            if any(
                not (structure_root / f"{instance_id}.json").is_file()
                for instance_id in agentless_physical
            ):
                continue
            if any(
                str(cell.get("technical_feasibility"))
                == "infeasible_pending_deterministic_replacement"
                for cell in by_key.values()
            ):
                continue
            selected_tasks.append(logical)
            partition_counts[partition] += 1
            selected.extend(
                by_key[(model, agent, condition)]
                for model in MODEL_KEYS
                for agent in AGENT_IDS
                for condition in CONDITIONS
            )
            if len(selected_tasks) == task_count:
                metadata = {
                    "logical_task_ids": selected_tasks,
                    "partition_task_counts": partition_counts,
                    "requested_cells": len(selected),
                    "models": list(MODEL_KEYS),
                    "agents": list(AGENT_IDS),
                    "conditions": list(CONDITIONS),
                    "per_model_agent_condition": task_count,
                }
                return selected, metadata
    raise ValueError(f"Only {len(selected_tasks)} complete eligible tasks were available")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("artifacts/full_study_plan.amendment02.json"),
    )
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/study_task_manifest.json"))
    parser.add_argument(
        "--replacements",
        type=Path,
        default=Path("artifacts/frozen/full_replacement_manifest.json"),
    )
    parser.add_argument("--prior-plan", type=Path, action="append", required=True)
    parser.add_argument("--accepted-manifest", type=Path)
    parser.add_argument(
        "--structure-root",
        type=Path,
        default=Path("data/cache/agentless_structures"),
    )
    parser.add_argument("--task-count", type=int, default=16)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--tranche-id", default="swebench-core-v1.5-tranche-06")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight-out", type=Path, required=True)
    args = parser.parse_args()
    plan = _load(args.plan)
    accepted_run_ids = (
        {str(value) for value in _load(args.accepted_manifest).get("run_ids") or []}
        if args.accepted_manifest
        else set()
    )
    selected, metadata = select_partition_priority_tranche(
        plan,
        _load(args.tasks),
        _load(args.replacements),
        [_load(path) for path in args.prior_plan],
        structure_root=args.structure_root,
        task_count=args.task_count,
        accepted_run_ids=accepted_run_ids,
    )
    selected_ids = {str(cell["run_id"]) for cell in selected}
    generated = datetime.now(UTC).isoformat()
    selection = {
        "kind": f"partition_priority_balanced_{len(selected)}",
        **metadata,
        "instance_ids": metadata["logical_task_ids"],
        "run_ids": [str(cell["run_id"]) for cell in selected],
        "primary_seed": PRIMARY_SEED,
        "selection_is_outcome_blind": True,
        "selection_rule": (
            "Traverse frozen task-manifest order by TRAIN, CALIBRATION, TEST priority; exclude "
            "logical tasks present in prior frozen tranche plans; require all 18 primary-seed "
            "model-agent-condition strata and every required Agentless structure."
        ),
        "outcome_artifacts_loaded": False,
    }
    output = {
        **plan,
        "generated_at_utc": generated,
        "tranche_id": args.tranche_id,
        "tranche_selection": selection,
        "cells": [
            *selected,
            *(cell for cell in plan["cells"] if str(cell["run_id"]) not in selected_ids),
        ],
        "selection_input_hashes": {
            args.plan.as_posix(): _sha256(args.plan),
            args.tasks.as_posix(): _sha256(args.tasks),
            args.replacements.as_posix(): _sha256(args.replacements),
            **{path.as_posix(): _sha256(path) for path in args.prior_plan},
            **(
                {args.accepted_manifest.as_posix(): _sha256(args.accepted_manifest)}
                if args.accepted_manifest
                else {}
            ),
        },
    }
    if args.protocol:
        output["inputs"] = {
            **(output.get("inputs") or {}),
            "protocol_sha256": _sha256(args.protocol),
        }
        output["active_protocol"] = {
            "path": args.protocol.as_posix(),
            "sha256": _sha256(args.protocol),
        }
    preflight = {
        "schema_version": 1,
        "status": "CPU_PREFLIGHT_PENDING",
        "generated_at_utc": generated,
        "requested_cells": len(selected),
        "tranche_selection": selection,
        "cells": selected,
    }
    for path, payload in ((args.out, output), (args.preflight_out, preflight)):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen tranche candidate: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": preflight["status"], **metadata}))


if __name__ == "__main__":
    main()
