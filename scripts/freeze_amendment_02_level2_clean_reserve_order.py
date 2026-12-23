"""Freeze the authorized Level-2 retry order before any new technical screen."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parents[1]
AMENDMENT_ID = "swebench-core-v1.5-amendment-02-replacement-governance"
SOURCE_INSTANCE = "pydata__xarray-3993"
CONDITION = "clean"
PRIOR_CANDIDATE = "pydata__xarray-6744"
TARGET_BAND = "15 min - 1 hour"
DIFFICULTY_ORDER = ("<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    frozen_band_candidates: list[dict[str, Any]],
    selected_instances: set[str],
    used_instances: set[str],
    other_governed_reservations: set[str],
    prior_screen: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if source["repo"] != "pydata/xarray" or source["partition"] != "train":
        raise ValueError("Source repository/split changed")
    if source["difficulty"] != "1-4 hours":
        raise ValueError("Source difficulty band changed")
    if abs(DIFFICULTY_ORDER.index(source["difficulty"]) - DIFFICULTY_ORDER.index(TARGET_BAND)) != 1:
        raise ValueError("Target band is not the nearest authorized Level-2 band")

    technical = list(prior_screen.get("technical_screen") or [])
    if len(technical) != 1:
        raise ValueError("Prior candidate screen must contain exactly one specification")
    prior = technical[0]
    if (
        prior.get("instance_id") != PRIOR_CANDIDATE
        or prior.get("condition") != CONDITION
        or prior.get("feasible") is not False
        or prior.get("reasons") != ["min_joint_primary_context_tokens>=12000"]
        or prior.get("lengths", {}).get("min_joint_primary_context_tokens") != 12_105
        or prior_screen.get("outcome_independent") is not True
        or prior_screen.get("inference_performed") is not False
    ):
        raise ValueError("Frozen xarray-6744 infeasibility evidence changed")

    rows = sorted(
        frozen_band_candidates,
        key=lambda row: (str(row["deterministic_rank"]), str(row["instance_id"])),
    )
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for band_position, row in enumerate(rows, start=1):
        instance_id = str(row["instance_id"])
        if row["repo"] != source["repo"] or row["difficulty"] != TARGET_BAND:
            raise ValueError("Frozen band candidate metadata changed")
        reasons = []
        if instance_id in selected_instances:
            reasons.append("selected_frozen_study_task")
        if instance_id in used_instances:
            reasons.append("already_used_by_level1_replacement")
        if instance_id in other_governed_reservations:
            reasons.append("reserved_by_other_amendment02_group")
        if instance_id == PRIOR_CANDIDATE:
            reasons.append("prior_level2_candidate_infeasible")
        normalized = {
            "instance_id": instance_id,
            "repository": row["repo"],
            "split_to_preserve": source["partition"],
            "source_difficulty_band": source["difficulty"],
            "candidate_difficulty_band": row["difficulty"],
            "difficulty_band_distance": 1,
            "base_commit": row["base_commit"],
            "version": row["version"],
            "deterministic_rank": row["deterministic_rank"],
            "frozen_band_position": band_position,
            "original_reserve_position": row["reserve_position"],
        }
        if reasons:
            excluded.append(normalized | {"exclusion_reasons": reasons})
        else:
            eligible.append(normalized | {"screen_order": len(eligible) + 1})
    if not eligible:
        raise ValueError("No authorized Level-2 clean retry candidate remains")
    return eligible, excluded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze metadata-only xarray-3993 clean Level-2 retry ordering"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/amendment_02_level2_clean_reserve_order.json"
        ),
    )
    args = parser.parse_args()
    tasks_path = ROOT / "artifacts/study_task_manifest.json"
    reserve_path = (
        ROOT / "artifacts/protocol_amendments/context_feasibility_reserve_order.json"
    )
    base_manifest_path = (
        ROOT / "artifacts/protocol_amendments/amendment_02_base_replacement_manifest.json"
    )
    governed_path = (
        ROOT / "artifacts/protocol_amendments/amendment_02_screen_candidates.json"
    )
    prior_screen_path = (
        ROOT
        / "artifacts/protocol_amendments/candidates/amendment_02/"
        "pydata--xarray-3993/clean/pydata--xarray-6744/pydata--xarray-6744.screen.json"
    )
    dataset_path = ROOT / "data/raw/swebench_verified/data/test-00000-of-00001.parquet"

    tasks = _load(tasks_path)
    reserve = _load(reserve_path)
    base_manifest = _load(base_manifest_path)
    governed = _load(governed_path)
    prior_screen = _load(prior_screen_path)
    source = next(row for row in tasks["tasks"] if row["instance_id"] == SOURCE_INSTANCE)
    selected_instances = {str(row["instance_id"]) for row in tasks["tasks"]}
    used_instances = {
        str(row["replacement_instance"]) for row in base_manifest["relationships"]
    }
    other_reservations = {
        str(row["replacement_instance_id"])
        for row in governed["groups"]
        if not (
            row["source_instance_id"] == SOURCE_INSTANCE
            and row["condition"] == CONDITION
        )
    }
    band_source = next(
        row
        for row in reserve["sources"]
        if row["source_instance_id"] == "pydata__xarray-6721"
    )
    frozen_band_candidates = list(band_source["ordered_reserve"])

    dataset_metadata = {
        str(row["instance_id"]): row
        for row in parquet.read_table(
            dataset_path,
            columns=["instance_id", "repo", "base_commit", "version", "difficulty"],
        ).to_pylist()
    }
    for row in frozen_band_candidates:
        metadata = dataset_metadata[str(row["instance_id"])]
        for field in ("repo", "base_commit", "version", "difficulty"):
            if str(row[field]) != str(metadata[field]):
                raise ValueError(f"Frozen reserve metadata mismatch: {row['instance_id']}/{field}")

    eligible, excluded = build_order(
        source=source,
        frozen_band_candidates=frozen_band_candidates,
        selected_instances=selected_instances,
        used_instances=used_instances,
        other_governed_reservations=other_reservations,
        prior_screen=prior_screen,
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
            "scope": "xarray-3993 clean deterministic Level-2 retry after xarray-6744",
            "first_feasible_wins": True,
            "level_3_authorized": False,
            "level_4_authorized": False,
            "cross_repository_authorized": False,
        },
        "outcome_independent": True,
        "inference_performed": False,
        "loaded_dataset_columns": [
            "instance_id",
            "repo",
            "base_commit",
            "version",
            "difficulty",
        ],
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
        "source_instance_id": SOURCE_INSTANCE,
        "condition": CONDITION,
        "source_repository": source["repo"],
        "source_split": source["partition"],
        "source_difficulty_band": source["difficulty"],
        "authorized_candidate_difficulty_band": TARGET_BAND,
        "selection_rule": (
            "Use the nearest available ordinal difficulty band within the same repository; "
            "preserve split/model/agent/condition/seed; exclude selected tasks, prior infeasible "
            "candidates, used reserves, and other governed reservations; then sort by the frozen "
            "Amendment 01 SHA-256 rank and instance_id. Screen in order and stop at first feasible."
        ),
        "prior_infeasible_candidate": {
            "instance_id": PRIOR_CANDIDATE,
            "condition": CONDITION,
            "min_joint_primary_context_tokens": 12_105,
            "primary_input_limit_tokens": 12_000,
            "reason": "min_joint_primary_context_tokens>=12000",
            "screen_path": prior_screen_path.relative_to(ROOT).as_posix(),
            "screen_sha256": _sha256(prior_screen_path),
        },
        "eligible_candidate_count": len(eligible),
        "eligible_candidates": eligible,
        "excluded_candidates": excluded,
        "input_hashes": {
            path.relative_to(ROOT).as_posix(): _sha256(path)
            for path in (
                tasks_path,
                reserve_path,
                base_manifest_path,
                governed_path,
                prior_screen_path,
                dataset_path,
            )
        },
    }
    output = ROOT / args.output
    _write_once(output, payload)
    digest = _sha256(output)
    hash_path = output.with_suffix(output.suffix + ".sha256")
    _write_once(
        hash_path,
        {
            "algorithm": "sha256",
            "path": output.relative_to(ROOT).as_posix(),
            "sha256": digest,
        },
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "eligible_candidates": [row["instance_id"] for row in eligible],
                "sha256": digest,
            }
        )
    )


if __name__ == "__main__":
    main()
