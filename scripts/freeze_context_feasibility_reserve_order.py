from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEED = "swebench-core-v1.5-amendment-01-context-feasibility-reserve"


def reserve_rank(instance_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{instance_id}".encode()).hexdigest()


def main() -> None:
    import pyarrow.parquet as parquet

    parser = argparse.ArgumentParser(
        description="Freeze outcome-independent replacement order for context infeasibility"
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.json")
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/context_feasibility_reserve_order.json"
        ),
    )
    args = parser.parse_args()
    task_manifest: dict[str, Any] = json.loads(args.tasks.read_text(encoding="utf-8"))
    selected = {str(row["instance_id"]) for row in task_manifest["tasks"]}
    # Read only technical/stratification columns. Gold patches, tests, outcomes, and
    # model results are deliberately never loaded into this process.
    columns = ["instance_id", "repo", "base_commit", "version", "difficulty"]
    rows = parquet.read_table(args.dataset, columns=columns).to_pylist()
    candidates = [row for row in rows if str(row["instance_id"]) not in selected]
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in candidates:
        key = (str(row["repo"]), str(row["difficulty"]))
        strata.setdefault(key, []).append(
            {
                "instance_id": str(row["instance_id"]),
                "repo": str(row["repo"]),
                "base_commit": str(row["base_commit"]),
                "version": str(row["version"]),
                "difficulty": str(row["difficulty"]),
                "deterministic_rank": reserve_rank(str(row["instance_id"])),
            }
        )
    for values in strata.values():
        values.sort(key=lambda row: (row["deterministic_rank"], row["instance_id"]))
        for index, row in enumerate(values, start=1):
            row["reserve_position"] = index

    sources = []
    for source in task_manifest["tasks"]:
        key = (str(source["repo"]), str(source["difficulty"]))
        sources.append(
            {
                "source_instance_id": str(source["instance_id"]),
                "repo": key[0],
                "difficulty": key[1],
                "partition_to_preserve": str(source["partition"]),
                "ordered_reserve": strata.get(key, []),
            }
        )
    payload = {
        "schema_version": 1,
        "reserve_id": SEED,
        "status": "FROZEN",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "outcome_independent": True,
        "selection_rule": (
            "For an Agentless task-condition declared infeasible by the frozen pre-inference "
            "screen, traverse ordered_reserve from position 1 and choose the first candidate that "
            "passes the identical screen for the same condition. Preserve model, agent, condition, "
            "seed, repository, difficulty, and source partition. A reserve candidate already used "
            "by an earlier replacement is skipped."
        ),
        "rank_function": "ascending sha256(reserve_id + ':' + instance_id), then instance_id",
        "loaded_dataset_columns": columns,
        "forbidden_inputs_not_loaded": [
            "patch",
            "test_patch",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "hints_text",
            "model_output",
            "resolved",
        ],
        "selected_task_count": len(selected),
        "reserve_candidate_count": len(candidates),
        "sources": sources,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": payload["status"],
                "sources": len(sources),
                "reserve_candidates": len(candidates),
            }
        )
    )


if __name__ == "__main__":
    main()
