"""Prepare the four explicitly governed Amendment 02 technical screens.

This stage is outcome blind and inference free. It accepts only the exact two
Level-2 mappings in the human authorization record and the two human-validated,
hash-frozen ambiguity candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

AMENDMENT_ID = "swebench-core-v1.5-amendment-02-replacement-governance"
ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def replacement_run_id(source_run_id: str, replacement_instance_id: str) -> str:
    suffix = replacement_instance_id.replace("__", "-").replace("_", "-")
    return f"{source_run_id}-amendment-02-replacement-{suffix}"


def validate_governed_groups(
    authorization: dict[str, Any], ambiguity: dict[str, Any]
) -> list[dict[str, Any]]:
    if authorization["level_2"]["status"] != "APPROVED":
        raise ValueError("Amendment 02 Level 2 is not human approved")
    if authorization["level_3_authorized"] or authorization["level_4_authorized"]:
        raise ValueError("Unexpected Level 3/4 authorization")
    if authorization["cross_repository_replacement_authorized"]:
        raise ValueError("Unexpected cross-repository authorization")
    if ambiguity.get("status") != "HUMAN_VALIDATED_FROZEN":
        raise ValueError("Ambiguity candidates are not human-validated and frozen")
    level_2 = [
        {
            "source_instance_id": row["source_instance_id"],
            "condition": row["condition"],
            "replacement_instance_id": row["replacement_instance_id"],
            "cell_count": row["cell_count"],
            "governance_level": 2,
            "ambiguity_candidate": None,
        }
        for row in authorization["level_2"]["approved_assignments"]
    ]
    ambiguity_groups = []
    for candidate in ambiguity["candidates"]:
        validation = candidate["human_validation"]
        if validation.get("status") != "APPROVED" or validation.get("solvable") is not True:
            raise ValueError(f"Ambiguity candidate is not approved: {candidate['candidate_id']}")
        ambiguity_groups.append(
            {
                "source_instance_id": candidate["original_instance_id"],
                "condition": "ambiguous_specification",
                "replacement_instance_id": candidate["proposed_reserve_instance_id"],
                "cell_count": candidate["proposed_replacement_relationship"][
                    "affected_cell_count"
                ],
                "governance_level": candidate["replacement_governance_level"],
                "ambiguity_candidate": candidate,
            }
        )
    groups = sorted(
        [*level_2, *ambiguity_groups],
        key=lambda row: (row["source_instance_id"], row["condition"]),
    )
    expected = {
        ("pydata__xarray-3993", "clean", "pydata__xarray-6744", 9),
        (
            "pydata__xarray-3993",
            "retrieval_degradation",
            "pydata__xarray-4966",
            3,
        ),
        (
            "pydata__xarray-3993",
            "ambiguous_specification",
            "pydata__xarray-6599",
            3,
        ),
        (
            "pydata__xarray-6721",
            "ambiguous_specification",
            "pydata__xarray-6938",
            3,
        ),
    }
    observed = {
        (
            row["source_instance_id"],
            row["condition"],
            row["replacement_instance_id"],
            row["cell_count"],
        )
        for row in groups
    }
    if observed != expected:
        raise ValueError(f"Authorized Amendment 02 group set changed: {observed}")
    replacements = [row["replacement_instance_id"] for row in groups]
    if len(replacements) != len(set(replacements)):
        raise ValueError("Amendment 02 reuses a reserve instance")
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare all human-governed Amendment 02 screen candidates"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/protocol_amendments/candidates/amendment_02"),
    )
    args = parser.parse_args()
    authorization = _load(
        ROOT / "artifacts/protocol_amendments/amendment_02_human_authorization.json"
    )
    ambiguity = _load(
        ROOT
        / "artifacts/private/protocol_amendments/amendment_02_ambiguity_review_packet.json"
    )
    tasks = _load(ROOT / "artifacts/study_task_manifest.json")
    conditions = _load(ROOT / "artifacts/study_condition_manifest.json")
    plan = _load(ROOT / "artifacts/full_study_plan.json")
    frozen_screen = _load(
        ROOT
        / "artifacts/protocol_amendments/agentless_context_feasibility_screen.json"
    )
    groups = validate_governed_groups(authorization, ambiguity)

    required_ids = {
        value
        for group in groups
        for value in (group["source_instance_id"], group["replacement_instance_id"])
    }
    dataset_path = ROOT / "data/raw/swebench_verified/data/test-00000-of-00001.parquet"
    dataset = {
        row["instance_id"]: row
        for row in parquet.read_table(
            dataset_path,
            columns=[
                "instance_id",
                "repo",
                "base_commit",
                "version",
                "difficulty",
                "problem_statement",
            ],
        ).to_pylist()
        if row["instance_id"] in required_ids
    }
    if set(dataset) != required_ids:
        raise ValueError("Required Amendment 02 task metadata is missing")
    source_tasks = {row["instance_id"]: row for row in tasks["tasks"]}
    source_conditions = {row["instance_id"]: row for row in conditions["tasks"]}
    infeasible_keys = {
        (row["run_id"], row["instance_id"], row["condition"])
        for row in frozen_screen["cells"]
        if row["feasible"] is False
    }
    outputs = []
    generated_at = datetime.now(UTC).isoformat()

    for group in groups:
        source_id = group["source_instance_id"]
        replacement_id = group["replacement_instance_id"]
        condition = group["condition"]
        source = source_tasks[source_id]
        replacement = dataset[replacement_id]
        if replacement["repo"] != source["repo"]:
            raise ValueError(f"Cross-repository replacement rejected: {replacement_id}")
        candidate = group["ambiguity_candidate"]
        replacement_task = {
            "instance_id": replacement_id,
            "repo": replacement["repo"],
            "base_commit": replacement["base_commit"],
            "version": replacement["version"],
            "difficulty": replacement["difficulty"],
            "partition": source["partition"],
            "protocol_amendment_reserve": True,
            "protocol_amendment_id": AMENDMENT_ID,
            "replaces_source_instance_id": source_id,
            "replacement_condition": condition,
            "replacement_indicator": True,
            "replacement_governance_level": group["governance_level"],
            "original_difficulty_band": source["difficulty"],
            "replacement_difficulty_band": replacement["difficulty"],
        }
        amended_tasks = {
            **tasks,
            "generated_at_utc": generated_at,
            "amendment_id": AMENDMENT_ID,
            "base_task_count": len(tasks["tasks"]),
            "tasks": [*tasks["tasks"], replacement_task],
            "task_count_including_reserve": len(tasks["tasks"]) + 1,
        }
        source_condition = source_conditions[source_id]
        replacement_condition: dict[str, Any] = {
            "instance_id": replacement_id,
            "clean_problem_sha256": _sha256_text(str(replacement["problem_statement"])),
            "retrieval_degradation": source_condition["retrieval_degradation"],
            "protocol_amendment_reserve": True,
            "protocol_amendment_id": AMENDMENT_ID,
            "replaces_source_instance_id": source_id,
            "replacement_condition": condition,
        }
        if candidate is not None:
            private_candidate = next(
                row
                for row in ambiguity["candidates"]
                if row["candidate_id"] == candidate["candidate_id"]
            )
            replacement_condition["ambiguous_specification"] = {
                "method": "remove_acceptance_or_solution_detail",
                "candidate_rationale": private_candidate[
                    "solvability_rationale_ai_only"
                ],
                "removals": [
                    {
                        "remove_start": row["remove_start"],
                        "remove_end": row["remove_end"],
                        "removed_text_sha256": row["removed_text_sha256"],
                    }
                    for row in private_candidate["transformation_spans"]
                ],
                "removed_characters": sum(
                    row["remove_end"] - row["remove_start"]
                    for row in private_candidate["transformation_spans"]
                ),
                "transformed_problem_sha256": private_candidate["candidate_sha256"],
                "human_validation": private_candidate["human_validation"],
            }
        else:
            replacement_condition["ambiguity_condition_not_authorized"] = True
        amended_conditions = {
            **conditions,
            "generated_at_utc": generated_at,
            "amendment_id": AMENDMENT_ID,
            "tasks": [*conditions["tasks"], replacement_condition],
            "task_count": len(conditions["tasks"]) + 1,
        }
        source_cells = [
            cell
            for cell in plan["cells"]
            if cell["instance_id"] == source_id
            and cell["agent_id"] == "agentless"
            and cell["condition"] == condition
            and (cell["run_id"], source_id, condition) in infeasible_keys
        ]
        if len(source_cells) != group["cell_count"]:
            raise ValueError(
                f"Expected {group['cell_count']} cells for {source_id}/{condition}; "
                f"found {len(source_cells)}"
            )
        candidate_cells = []
        for source_cell in source_cells:
            cell = dict(source_cell)
            cell["run_id"] = replacement_run_id(source_cell["run_id"], replacement_id)
            cell["instance_id"] = replacement_id
            cell["state"] = "pending"
            cell["protocol_replacement_for_run_id"] = source_cell["run_id"]
            cell["protocol_amendment_id"] = AMENDMENT_ID
            candidate_cells.append(cell)
        candidate_plan = {
            "schema_version": 1,
            "status": "TECHNICAL_PREFLIGHT_ONLY_NO_INFERENCE",
            "generated_at_utc": generated_at,
            "requested_cells": len(candidate_cells),
            "cells": candidate_cells,
        }
        directory = (
            args.output_root
            / source_id.replace("__", "--")
            / condition
            / replacement_id.replace("__", "--")
        )
        stem = replacement_id.replace("__", "--")
        task_path = directory / f"{stem}.task_manifest.json"
        condition_path = directory / f"{stem}.condition_manifest.json"
        plan_path = directory / f"{stem}.screen_plan.json"
        _write(task_path, amended_tasks)
        _write(condition_path, amended_conditions)
        _write(plan_path, candidate_plan)
        outputs.append(
            {
                "source_instance_id": source_id,
                "condition": condition,
                "replacement_instance_id": replacement_id,
                "cell_count": len(candidate_cells),
                "governance_level": group["governance_level"],
                "original_difficulty_band": source["difficulty"],
                "replacement_difficulty_band": replacement["difficulty"],
                "task_manifest": task_path.as_posix(),
                "condition_manifest": condition_path.as_posix(),
                "screen_plan": plan_path.as_posix(),
                "screen_output": (directory / f"{stem}.screen.json").as_posix(),
            }
        )

    manifest = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "status": "SCREEN_CANDIDATES_PREPARED_NO_INFERENCE",
        "generated_at_utc": generated_at,
        "outcome_independent": True,
        "inference_performed": False,
        "group_count": len(outputs),
        "cell_count": sum(row["cell_count"] for row in outputs),
        "groups": outputs,
    }
    manifest_path = ROOT / "artifacts/protocol_amendments/amendment_02_screen_candidates.json"
    _write(manifest_path, manifest)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
