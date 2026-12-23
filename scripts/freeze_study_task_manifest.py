from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_manifest(
    candidate: dict[str, Any],
    conditions: dict[str, Any],
    feasibility: dict[str, Any],
    acquisition: dict[str, Any],
    precision: dict[str, Any],
    *,
    candidate_sha256: str,
    feasibility_sha256: str,
) -> dict[str, Any]:
    task_ids = [str(row["instance_id"]) for row in candidate["tasks"]]
    if len(task_ids) != 100 or len(task_ids) != len(set(task_ids)):
        raise ValueError("Candidate must contain 100 unique tasks")
    ambiguity_ids = set(candidate["condition_subsets"]["ambiguous_specification"])
    reviewed_ids = {str(row["instance_id"]) for row in conditions["tasks"]}
    if conditions.get("status") != "HUMAN_VALIDATED_FROZEN":
        raise ValueError("Ambiguity condition manifest is not frozen")
    if reviewed_ids != ambiguity_ids or any(
        row["ambiguous_specification"]["human_validation"]["status"] != "APPROVED"
        or row["ambiguous_specification"]["human_validation"]["solvable"] is not True
        for row in conditions["tasks"]
    ):
        raise ValueError("Ambiguity approvals do not match the selected subset")
    if conditions.get("gold_changed_files_used") is not False:
        raise ValueError("Condition review must not use gold changed files")
    if int(conditions["selection_seed"]) != int(candidate["selection_seed"]):
        raise ValueError("Condition and task selection seeds differ")

    if (
        feasibility.get("status") != "PASS"
        or int(feasibility.get("task_count", 0)) != 100
        or int(feasibility.get("available_count", 0)) != 100
        or int(feasibility.get("unavailable_count", -1)) != 0
        or feasibility.get("task_manifest_sha256") != candidate_sha256
    ):
        raise ValueError("Study image feasibility evidence does not pass for this candidate")
    if (
        acquisition.get("status") != "PASS"
        or acquisition.get("passed") is not True
        or int(acquisition.get("expected_images", 0)) != 100
        or int(acquisition.get("artifact_images", 0)) != 100
        or int(acquisition.get("docker_tags_verified", 0)) != 100
        or acquisition.get("errors")
        or acquisition.get("feasibility_manifest_sha256") != feasibility_sha256
    ):
        raise ValueError("Study image acquisition evidence is incomplete")

    checks = precision.get("checks") or {}
    if (
        precision.get("status") != "ADEQUATE_WITH_LIMITATIONS"
        or not checks
        or not all(value is True for value in checks.values())
        or (precision.get("inputs") or {}).get("task_manifest_sha256") != candidate_sha256
    ):
        raise ValueError("Study precision evidence does not pass for this candidate")

    frozen = deepcopy(candidate)
    frozen["status"] = "FROZEN"
    frozen["frozen_at_utc"] = datetime.now(UTC).isoformat()
    frozen["freeze_evidence"] = {
        "candidate_sha256": candidate_sha256,
        "condition_status": conditions["status"],
        "condition_reviewers": conditions["human_reviewers"],
        "image_feasibility_status": feasibility["status"],
        "image_acquisition_status": acquisition["status"],
        "precision_status": precision["status"],
        "precision_limitations": precision.get("limitations", []),
    }
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the full-study task selection after all design gates pass."
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("artifacts/study_task_manifest.candidate.json"),
    )
    parser.add_argument(
        "--conditions", type=Path, default=Path("artifacts/study_condition_manifest.json")
    )
    parser.add_argument(
        "--feasibility",
        type=Path,
        default=Path("artifacts/study_image_feasibility.candidate.json"),
    )
    parser.add_argument(
        "--acquisition",
        type=Path,
        default=Path("artifacts/study_image_acquisition.json"),
    )
    parser.add_argument(
        "--precision", type=Path, default=Path("artifacts/study_precision_audit.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/study_task_manifest.json")
    )
    args = parser.parse_args()

    frozen = freeze_manifest(
        _load(args.candidate),
        _load(args.conditions),
        _load(args.feasibility),
        _load(args.acquisition),
        _load(args.precision),
        candidate_sha256=digest(args.candidate),
        feasibility_sha256=digest(args.feasibility),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
