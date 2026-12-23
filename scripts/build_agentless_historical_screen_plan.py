"""Build an outcome-blind screen plan from historical Agentless run identities."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def model_key(model_id: str) -> str:
    lowered = model_id.lower()
    if "qwen" in lowered:
        return "qwen3_8b"
    if "mistral" in lowered:
        return "mistral_7b_instruct_v03"
    if "gemma" in lowered:
        return "gemma_3_12b_it"
    raise ValueError(f"Unknown frozen model: {model_id}")


def build_plan(runs_root: Path) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for record_path in sorted(runs_root.glob("*/run_record.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("agent_id") != "agentless":
            continue
        # Deliberately copy identity/configuration only. Outcome and evaluation fields are unused.
        cells.append(
            {
                "run_id": str(record["run_id"]),
                "instance_id": str(record["task_id"]),
                "model_key": model_key(str(record["model_id"])),
                "agent_id": "agentless",
                "condition": str(record["condition"]),
                "seed": int(record["seed"]),
            }
        )
    return {
        "schema_version": 1,
        "status": "OUTCOME_BLIND_HISTORICAL_SCREEN_PLAN",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "forbidden_fields_loaded": [
            "status",
            "resolved",
            "evaluation_path",
            "submission_sha256",
        ],
        "cells": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = build_plan(args.runs_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"historical_agentless_executions": len(payload["cells"])}))


if __name__ == "__main__":
    main()
