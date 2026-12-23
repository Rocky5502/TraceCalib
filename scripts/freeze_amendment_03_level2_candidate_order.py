"""Freeze the authorized Amendment-03 nearest-difficulty candidate order."""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
AMENDMENT_ID = "swebench-core-v1.5-amendment-03-context-screening"
RESERVE_ID = "swebench-core-v1.5-amendment-01-context-feasibility-reserve"
SOURCE_INSTANCE = "astropy__astropy-13977"
SOURCE_RUN_ID = (
    "study-qwen3-8b-agentless-ambiguous-specification-seed-20260825-"
    "astropy-astropy-13977"
)
DIFFICULTY_ORDER = ("<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rank(instance_id: str) -> str:
    return hashlib.sha256(f"{RESERVE_ID}:{instance_id}".encode()).hexdigest()


def _write_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_order(
    *,
    source: dict[str, Any],
    rows: list[dict[str, Any]],
    selected_instances: set[str],
    used_instances: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_band = str(source["difficulty"])
    source_position = DIFFICULTY_ORDER.index(source_band)
    repository_rows = [row for row in rows if str(row["repo"]) == str(source["repo"])]
    available_distances = sorted(
        {
            abs(DIFFICULTY_ORDER.index(str(row["difficulty"])) - source_position)
            for row in repository_rows
            if str(row["difficulty"]) in DIFFICULTY_ORDER
            and str(row["difficulty"]) != source_band
        }
    )
    if not available_distances:
        raise ValueError("No alternate difficulty band exists in the source repository")
    nearest_distance = available_distances[0]
    universe = [
        row
        for row in repository_rows
        if abs(DIFFICULTY_ORDER.index(str(row["difficulty"])) - source_position)
        == nearest_distance
    ]
    universe.sort(key=lambda row: (_rank(str(row["instance_id"])), str(row["instance_id"])))

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for frozen_position, row in enumerate(universe, start=1):
        instance_id = str(row["instance_id"])
        reasons: list[str] = []
        if instance_id in selected_instances:
            reasons.append("selected_frozen_study_task")
        if instance_id in used_instances:
            reasons.append("already_used_by_frozen_replacement")
        problem = str(row["problem_statement"])
        try:
            spans, method, rationale = _curated_candidate(instance_id, problem)
            transformed = problem
            for start, end in reversed(spans):
                transformed = transformed[:start] + transformed[end:]
            transform = {
                "available": True,
                "method": method,
                "rationale": rationale,
                "clean_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
                "transformed_problem_sha256": hashlib.sha256(transformed.encode()).hexdigest(),
                "removed_text_sha256": [
                    hashlib.sha256(problem[start:end].encode()).hexdigest()
                    for start, end in spans
                ],
            }
        except (ValueError, IndexError) as error:
            reasons.append("ambiguity_transformation_unavailable")
            transform = {
                "available": False,
                "failure_class": type(error).__name__,
            }
        normalized = {
            "instance_id": instance_id,
            "repository": str(row["repo"]),
            "split_to_preserve": str(source["partition"]),
            "source_difficulty_band": source_band,
            "candidate_difficulty_band": str(row["difficulty"]),
            "difficulty_band_distance": nearest_distance,
            "base_commit": str(row["base_commit"]),
            "version": str(row["version"]),
            "deterministic_rank": _rank(instance_id),
            "frozen_universe_position": frozen_position,
            "ambiguity_transform": transform,
        }
        if reasons:
            excluded.append(normalized | {"exclusion_reasons": reasons})
        else:
            eligible.append(normalized | {"screen_order": len(eligible) + 1})
    return eligible, excluded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/amendment_03_level2_candidate_order.json"
        ),
    )
    args = parser.parse_args()
    tasks_path = ROOT / "artifacts/study_task_manifest.amendment02.json"
    replacements_path = ROOT / "artifacts/frozen/full_replacement_manifest.json"
    prior_order_path = ROOT / "artifacts/protocol_amendments/amendment_03_candidate_order.json"
    prior_result_path = (
        ROOT
        / "artifacts/protocol_amendments/"
        "swebench-core-v1.5-amendment-03-context-screening.json"
    )
    dataset_path = ROOT / "data/raw/swebench_verified/data/test-00000-of-00001.parquet"

    tasks = _load(tasks_path)
    replacements = _load(replacements_path)
    prior_order = _load(prior_order_path)
    prior_result = _load(prior_result_path)
    source = next(row for row in tasks["tasks"] if row["instance_id"] == SOURCE_INSTANCE)
    if str(source["repo"]) != "astropy/astropy" or str(source["partition"]) != "test":
        raise ValueError("Source repository/split changed")
    if str(source["difficulty"]) != "15 min - 1 hour":
        raise ValueError("Source difficulty changed")
    if prior_order.get("status") != "FROZEN_BEFORE_SCREENING":
        raise ValueError("Prior same-difficulty order is not frozen")
    if prior_result.get("status") != "BLOCKED_NO_AUTHORIZED_FEASIBLE_CANDIDATE":
        raise ValueError("Prior same-difficulty screen is not exhausted")
    if prior_result.get("inference_performed") is not False:
        raise ValueError("Prior screen unexpectedly performed inference")

    columns = [
        "instance_id",
        "repo",
        "base_commit",
        "version",
        "difficulty",
        "problem_statement",
    ]
    rows = parquet.read_table(dataset_path, columns=columns).to_pylist()
    selected = {str(row["instance_id"]) for row in tasks["tasks"]}
    used = {str(row["replacement_instance"]) for row in replacements["relationships"]}
    eligible, excluded = build_order(
        source=source,
        rows=rows,
        selected_instances=selected,
        used_instances=used,
    )
    generated_at = datetime.now(UTC).isoformat()
    payload = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "status": "FROZEN_BEFORE_SCREENING",
        "frozen_at_utc": generated_at,
        "authorization": {
            "status": "USER_AUTHORIZED",
            "recorded_at_utc": generated_at,
            "scope": "one same-repository nearest-difficulty Level-2 fallback",
            "first_feasible_wins": True,
            "level_3_authorized": False,
            "level_4_authorized": False,
            "cross_repository_authorized": False,
            "context_cap_increase_authorized": False,
            "truncation_authorized": False,
        },
        "outcome_independent": True,
        "inference_performed": False,
        "source": {
            "run_id": SOURCE_RUN_ID,
            "instance_id": SOURCE_INSTANCE,
            "repository": source["repo"],
            "split": source["partition"],
            "difficulty": source["difficulty"],
            "model_key": "qwen3_8b",
            "agent_id": "agentless",
            "condition": "ambiguous_specification",
            "seed": 20260825,
        },
        "nearest_difficulty_bands": ["<15 min fix", "1-4 hours"],
        "selection_rule": (
            "Within the source repository and split, take every candidate in either equally "
            "nearest ordinal difficulty band; exclude frozen study tasks, used replacements, "
            "and candidates without a deterministic ambiguity transform; sort by ascending "
            "sha256(reserve_id + ':' + instance_id), then instance_id; screen in exact order; "
            "the first feasible candidate wins."
        ),
        "rank_function": "ascending sha256(reserve_id + ':' + instance_id), then instance_id",
        "reserve_id": RESERVE_ID,
        "eligible_candidate_count": len(eligible),
        "eligible_candidates": eligible,
        "excluded_candidate_count": len(excluded),
        "excluded_candidates": excluded,
        "loaded_dataset_columns": columns,
        "forbidden_inputs_not_loaded": [
            "patch",
            "test_patch",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "hints_text",
            "model_output",
            "resolved",
            "hidden_tests",
        ],
        "input_hashes": {
            path.relative_to(ROOT).as_posix(): _sha256(path)
            for path in (
                tasks_path,
                replacements_path,
                prior_order_path,
                prior_result_path,
                dataset_path,
            )
        },
    }
    output = ROOT / args.output
    _write_once(output, payload)
    _write_once(
        output.with_suffix(output.suffix + ".sha256"),
        {
            "algorithm": "sha256",
            "path": output.relative_to(ROOT).as_posix(),
            "sha256": _sha256(output),
        },
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "universe": len(eligible) + len(excluded),
                "eligible": [row["instance_id"] for row in eligible],
                "sha256": _sha256(output),
            }
        )
    )


if __name__ == "__main__":
    main()
