"""Prepare one outcome-blind Amendment-03 ambiguity replacement candidate."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

try:
    from scripts.prepare_condition_manifest import _curated_candidate
except ModuleNotFoundError:
    from prepare_condition_manifest import _curated_candidate

AMENDMENT_ID = "swebench-core-v1.5-amendment-03-context-screening"
SOURCE_RUN_ID = (
    "study-qwen3-8b-agentless-ambiguous-specification-seed-20260825-astropy-astropy-13977"
)
SOURCE_INSTANCE = "astropy__astropy-13977"
DIFFICULTY_ORDER = ("<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_instance_id")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.amendment02.json")
    )
    parser.add_argument(
        "--conditions",
        type=Path,
        default=Path("artifacts/study_condition_manifest.amendment02.json"),
    )
    parser.add_argument(
        "--plan", type=Path, default=Path("artifacts/full_study_plan.amendment02.json")
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/protocol_amendments/candidates/amendment_03"),
    )
    parser.add_argument(
        "--allow-nearest-difficulty",
        action="store_true",
        help="Allow an explicitly authorized adjacent difficulty band.",
    )
    args = parser.parse_args()
    tasks = _load(args.tasks)
    conditions = _load(args.conditions)
    plan = _load(args.plan)
    rows = {
        row["instance_id"]: row
        for row in parquet.read_table(
            args.dataset,
            columns=[
                "instance_id",
                "repo",
                "base_commit",
                "version",
                "difficulty",
                "problem_statement",
            ],
        ).to_pylist()
        if row["instance_id"] in {SOURCE_INSTANCE, args.candidate_instance_id}
    }
    if set(rows) != {SOURCE_INSTANCE, args.candidate_instance_id}:
        raise ValueError("Source or candidate dataset metadata is missing")
    source_task = next(row for row in tasks["tasks"] if row["instance_id"] == SOURCE_INSTANCE)
    candidate = rows[args.candidate_instance_id]
    if candidate["repo"] != source_task["repo"]:
        raise ValueError("Cross-repository replacement is forbidden")
    if candidate["difficulty"] != source_task["difficulty"]:
        source_position = DIFFICULTY_ORDER.index(str(source_task["difficulty"]))
        candidate_position = DIFFICULTY_ORDER.index(str(candidate["difficulty"]))
        if not args.allow_nearest_difficulty or abs(source_position - candidate_position) != 1:
            raise ValueError("Difficulty stratum must be preserved or explicitly adjacent")
    problem = str(candidate["problem_statement"])
    spans, method, rationale = _curated_candidate(args.candidate_instance_id, problem)
    transformed = problem
    for start, end in reversed(spans):
        transformed = transformed[:start] + transformed[end:]
    generated = datetime.now(UTC).isoformat()
    removals = [
        {
            "remove_start": start,
            "remove_end": end,
            "removed_text_sha256": _sha256_text(problem[start:end]),
        }
        for start, end in spans
    ]
    condition_row = {
        "instance_id": args.candidate_instance_id,
        "clean_problem_sha256": _sha256_text(problem),
        "protocol_amendment_reserve": True,
        "protocol_amendment_id": AMENDMENT_ID,
        "replaces_source_instance_id": SOURCE_INSTANCE,
        "replacement_condition": "ambiguous_specification",
        "ambiguous_specification": {
            "method": method,
            "candidate_rationale": rationale,
            "removals": removals,
            "removed_characters": sum(end - start for start, end in spans),
            "transformed_problem_sha256": _sha256_text(transformed),
            "human_validation": {
                "status": "PENDING",
                "reviewer": None,
                "reviewed_at_utc": None,
                "solvable": None,
                "notes": None,
            },
        },
    }
    task_row = {
        "instance_id": args.candidate_instance_id,
        "repo": candidate["repo"],
        "base_commit": candidate["base_commit"],
        "version": candidate["version"],
        "difficulty": candidate["difficulty"],
        "partition": source_task["partition"],
        "protocol_amendment_reserve": True,
        "protocol_amendment_id": AMENDMENT_ID,
        "replaces_source_instance_id": SOURCE_INSTANCE,
        "replacement_condition": "ambiguous_specification",
    }
    source_cell = next(row for row in plan["cells"] if row["run_id"] == SOURCE_RUN_ID)
    suffix = args.candidate_instance_id.replace("__", "-").replace("_", "-")
    replacement_cell = {
        **source_cell,
        "run_id": f"{SOURCE_RUN_ID}-amendment-03-replacement-{suffix}",
        "instance_id": args.candidate_instance_id,
        "state": "pending",
        "technical_feasibility": "pending_amendment_03_screen",
        "protocol_replacement_for_run_id": SOURCE_RUN_ID,
        "protocol_amendment_id": AMENDMENT_ID,
    }
    stem = args.candidate_instance_id.replace("__", "--")
    output = args.output_root / stem
    _write(
        output / "task_manifest.json",
        {**tasks, "tasks": [*tasks["tasks"], task_row], "generated_at_utc": generated},
    )
    _write(
        output / "condition_manifest.json",
        {
            **conditions,
            "tasks": [*conditions["tasks"], condition_row],
            "generated_at_utc": generated,
        },
    )
    _write(
        output / "screen_plan.json",
        {
            "schema_version": 1,
            "status": "TECHNICAL_PREFLIGHT_ONLY_NO_INFERENCE",
            "generated_at_utc": generated,
            "requested_cells": 1,
            "cells": [replacement_cell],
        },
    )
    _write(
        output / "ambiguity_review_packet.json",
        {
            "schema_version": 1,
            "status": "HUMAN_SOLVABILITY_REVIEW_PENDING",
            "generated_at_utc": generated,
            "model_inference_performed": False,
            "candidate_instance_id": args.candidate_instance_id,
            "original_issue_text": problem,
            "transformed_issue_text": transformed,
            "exact_textual_diff": "".join(
                difflib.unified_diff(
                    problem.splitlines(keepends=True),
                    transformed.splitlines(keepends=True),
                    fromfile="reserve_original_issue",
                    tofile="ambiguity_candidate_issue",
                )
            ),
            "transformation": condition_row["ambiguous_specification"],
            "forbidden_fields_loaded": False,
        },
    )
    print(json.dumps({"candidate": args.candidate_instance_id, "output": str(output)}))


if __name__ == "__main__":
    main()
