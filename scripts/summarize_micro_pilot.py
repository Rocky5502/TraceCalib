from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_RUN_IDS = (
    "micro-mini-qwen-clean-astropy-13236-r2",
    "micro-mini-mistral-clean-astropy-13236-r3",
    "micro-agentless-qwen-clean-astropy-13236-r3",
    "micro-agentless-mistral-clean-astropy-13236-r2",
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the amended four-cell micro-pilot")
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/micro_pilot_summary.json"))
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for run_id in DEFAULT_RUN_IDS:
        run_dir = args.runs_root / run_id
        record = _load(run_dir / "run_record.json")
        evaluation = _load(run_dir / "evaluation" / "summary.json")
        if record.get("run_id") != run_id or evaluation.get("run_id") != run_id:
            raise ValueError(f"Run identity mismatch under {run_dir}")
        rows.append(
            {
                "run_id": run_id,
                "agent_id": record["agent_id"],
                "model_id": record["model_id"],
                "condition": record["condition"],
                "seed": record["seed"],
                "normalized_events": record.get("normalized_event_count")
                or record.get("tool_calls"),
                "input_tokens": record["input_tokens"],
                "output_tokens": record["output_tokens"],
                "wall_seconds": record["wall_seconds"],
                "submission_sha256": record["submission_sha256"],
                "empty_patch": evaluation["empty_patch"],
                "harness_completed": evaluation["completed"],
                "resolved": evaluation["resolved"],
                "harness_error": evaluation["harness_error"],
                "workspace_diff_fallback_used": record.get(
                    "workspace_diff_fallback_used", False
                ),
                "wrapper_file_path_recovery": record.get(
                    "wrapper_file_path_recovery", False
                ),
                "baseline_filtered_files": record.get("baseline_filtered_files", []),
            }
        )

    output = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "scope": "engineering_micro_pilot_only",
        "instance_ids": ["astropy__astropy-13236"],
        "agents": sorted({row["agent_id"] for row in rows}),
        "models": sorted({row["model_id"] for row in rows}),
        "conditions": sorted({row["condition"] for row in rows}),
        "amended_endpoint_runs": len(rows),
        "nonempty_patches": sum(not row["empty_patch"] for row in rows),
        "harness_completed": sum(row["harness_completed"] for row in rows),
        "resolved": sum(row["resolved"] for row in rows),
        "harness_errors": sum(row["harness_error"] for row in rows),
        "infrastructure_failure_rate": sum(row["harness_error"] for row in rows) / len(rows),
        "scientific_pilot_complete": False,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
