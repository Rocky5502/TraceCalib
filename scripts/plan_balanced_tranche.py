from __future__ import annotations

import argparse
import json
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


def select_balanced_tranche(
    plan: dict[str, Any], instance_id: str, structure_root: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    structure_path = structure_root / f"{instance_id}.json"
    if not structure_path.is_file():
        raise ValueError(f"Missing prepared Agentless structure: {structure_path}")
    cells = list(plan.get("cells") or [])
    by_key = {
        (str(cell["model_key"]), str(cell["agent_id"]), str(cell["condition"])): cell
        for cell in cells
        if str(cell.get("instance_id")) == instance_id
        and int(cell.get("seed", -1)) == PRIMARY_SEED
        and str(cell.get("replicate_kind")) == "primary"
    }
    expected = [
        (model_key, agent_id, condition)
        for model_key in MODEL_KEYS
        for agent_id in AGENT_IDS
        for condition in CONDITIONS
    ]
    missing = [key for key in expected if key not in by_key]
    if missing:
        raise ValueError(f"Balanced tranche is incomplete for {instance_id}: {missing}")
    selected = [by_key[key] for key in expected]
    selected_ids = {str(cell["run_id"]) for cell in selected}
    reordered = selected + [cell for cell in cells if str(cell["run_id"]) not in selected_ids]
    output = dict(plan)
    output["generated_at_utc"] = datetime.now(UTC).isoformat()
    output["cells"] = reordered
    output["tranche_selection"] = {
        "kind": "balanced_monitored_v1",
        "instance_id": instance_id,
        "primary_seed": PRIMARY_SEED,
        "selected_cells": len(selected),
        "models": list(MODEL_KEYS),
        "agents": list(AGENT_IDS),
        "conditions": list(CONDITIONS),
        "run_ids": [str(cell["run_id"]) for cell in selected],
        "selection_is_outcome_blind": True,
    }
    return output, selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an outcome-blind balanced study tranche")
    parser.add_argument("--plan", type=Path, default=Path("artifacts/full_study_plan.json"))
    parser.add_argument("--instance-id", required=True)
    parser.add_argument(
        "--structure-root", type=Path, default=Path("data/cache/agentless_structures")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    output, selected = select_balanced_tranche(
        _load(args.plan), args.instance_id, args.structure_root
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": output.get("status"),
                "instance_id": args.instance_id,
                "selected_cells": len(selected),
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
