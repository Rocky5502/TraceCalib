from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODEL_KEYS = ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
AGENT_IDS = ("mini_swe_agent", "agentless")
CONDITIONS = ("clean", "ambiguous_specification", "retrieval_degradation")
PRIMARY_SEED = 20260825


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _repository(instance_id: str) -> str:
    return instance_id.split("__", maxsplit=1)[0]


def select_progressive_balanced_tranche(
    plan: dict[str, Any],
    *,
    prior_audit: dict[str, Any] | Sequence[dict[str, Any]],
    structure_root: Path,
    task_count: int = 2,
    tranche_id: str | None = None,
    tranche_kind: str | None = None,
    task_manifest: dict[str, Any] | None = None,
    partition_priority: Sequence[str] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if task_count <= 0:
        raise ValueError("task_count must be positive")
    expected = {
        (model_key, agent_id, condition)
        for model_key in MODEL_KEYS
        for agent_id in AGENT_IDS
        for condition in CONDITIONS
    }
    prior_audits = [prior_audit] if isinstance(prior_audit, dict) else list(prior_audit)
    prior_instances = {
        str(cell["instance_id"])
        for audit in prior_audits
        for cell in (audit.get("cells") or [])
    }
    cells = list(plan.get("cells") or [])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    instance_order: list[str] = []
    for cell in cells:
        instance_id = str(cell.get("instance_id"))
        if instance_id not in grouped:
            instance_order.append(instance_id)
        if (
            int(cell.get("seed", -1)) == PRIMARY_SEED
            and str(cell.get("replicate_kind")) == "primary"
        ):
            grouped[instance_id].append(cell)

    task_partitions = {
        str(row["instance_id"]): str(row["partition"])
        for row in ((task_manifest or {}).get("tasks") or [])
    }
    priority_index = {
        partition: index for index, partition in enumerate(partition_priority)
    }
    if partition_priority:
        frozen_order = {instance_id: index for index, instance_id in enumerate(instance_order)}
        instance_order = sorted(
            instance_order,
            key=lambda instance_id: (
                priority_index.get(task_partitions.get(instance_id, ""), len(priority_index)),
                frozen_order[instance_id],
            ),
        )

    selected_instances: list[str] = []
    selected_repositories: set[str] = set()
    selected: list[dict[str, Any]] = []
    for instance_id in instance_order:
        repository = _repository(instance_id)
        candidates = grouped[instance_id]
        by_key = {
            (str(cell["model_key"]), str(cell["agent_id"]), str(cell["condition"])): cell
            for cell in candidates
        }
        if (
            instance_id in prior_instances
            or repository in selected_repositories
            or set(by_key) != expected
            or not (structure_root / f"{instance_id}.json").is_file()
            or any(
                str(cell.get("technical_feasibility"))
                == "infeasible_pending_deterministic_replacement"
                for cell in by_key.values()
            )
        ):
            continue
        selected_instances.append(instance_id)
        selected_repositories.add(repository)
        selected.extend(
            by_key[(model_key, agent_id, condition)]
            for model_key in MODEL_KEYS
            for agent_id in AGENT_IDS
            for condition in CONDITIONS
        )
        if len(selected_instances) == task_count:
            break

    if len(selected_instances) != task_count:
        raise ValueError(
            f"Only {len(selected_instances)} eligible repository-distinct tasks were available"
        )
    selected_ids = {str(cell["run_id"]) for cell in selected}
    requested_cells = len(selected)
    resolved_tranche_id = tranche_id or f"balanced-progressive-{requested_cells}"
    resolved_tranche_kind = tranche_kind or f"balanced_progressive_{requested_cells}"
    output = dict(plan)
    output["generated_at_utc"] = datetime.now(UTC).isoformat()
    output["tranche_id"] = resolved_tranche_id
    output["cells"] = [
        *selected,
        *(cell for cell in cells if str(cell["run_id"]) not in selected_ids),
    ]
    output["tranche_selection"] = {
        "kind": resolved_tranche_kind,
        "requested_cells": requested_cells,
        "task_count": task_count,
        "instance_ids": selected_instances,
        "repositories": sorted(selected_repositories),
        "partitions": {
            partition: sum(
                task_partitions.get(instance_id) == partition
                for instance_id in selected_instances
            )
            for partition in sorted(set(task_partitions.values()))
            if any(task_partitions.get(item) == partition for item in selected_instances)
        },
        "partition_priority": list(partition_priority),
        "primary_seed": PRIMARY_SEED,
        "models": list(MODEL_KEYS),
        "agents": list(AGENT_IDS),
        "conditions": list(CONDITIONS),
        "per_model_agent_condition": task_count,
        "run_ids": [str(cell["run_id"]) for cell in selected],
        "selection_is_outcome_blind": True,
        "selection_rule": (
            "First primary-seed tasks in frozen plan order with all 18 strata technically "
            "feasible, a prepared Agentless structure, no prior accepted-tranche identity, "
            "and a repository not already selected for this tranche."
        ),
    }
    return output, selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the next repository-distinct balanced progressive tranche"
    )
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--prior-audit",
        type=Path,
        required=True,
        action="append",
        help="Accepted prior tranche audit; repeat to exclude all previously accepted tasks",
    )
    parser.add_argument(
        "--structure-root", type=Path, default=Path("data/cache/agentless_structures")
    )
    parser.add_argument("--task-count", type=int, default=2)
    parser.add_argument("--task-manifest", type=Path)
    parser.add_argument(
        "--partition-priority",
        default="",
        help="Comma-separated outcome-blind partition priority, for example train,calibration,test",
    )
    parser.add_argument(
        "--tranche-id",
        help="Frozen identifier; defaults to balanced-progressive-<cell-count>",
    )
    parser.add_argument(
        "--tranche-kind",
        help="Accounting kind; defaults to balanced_progressive_<cell-count>",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output, selected = select_progressive_balanced_tranche(
        _load(args.plan),
        prior_audit=[_load(path) for path in args.prior_audit],
        structure_root=args.structure_root,
        task_count=args.task_count,
        tranche_id=args.tranche_id,
        tranche_kind=args.tranche_kind,
        task_manifest=_load(args.task_manifest) if args.task_manifest else None,
        partition_priority=tuple(
            value.strip() for value in args.partition_priority.split(",") if value.strip()
        ),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": output.get("status"),
                "selected_cells": len(selected),
                "instance_ids": output["tranche_selection"]["instance_ids"],
                "repositories": output["tranche_selection"]["repositories"],
                "model_agent_pairs": len(
                    {(cell["model_key"], cell["agent_id"]) for cell in selected}
                ),
                "conditions": sorted({str(cell["condition"]) for cell in selected}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
