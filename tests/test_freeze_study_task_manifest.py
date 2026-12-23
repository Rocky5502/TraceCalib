from __future__ import annotations

import pytest

from scripts.freeze_study_task_manifest import freeze_manifest


def _payloads() -> tuple[dict, dict, dict, dict, dict]:
    ids = [f"repo__task-{index}" for index in range(100)]
    ambiguity = ids[:40]
    candidate = {
        "status": "CANDIDATE_PENDING_FEASIBILITY_AND_AMBIGUITY_REVIEW",
        "selection_seed": 7,
        "tasks": [{"instance_id": value} for value in ids],
        "condition_subsets": {"ambiguous_specification": ambiguity},
    }
    conditions = {
        "status": "HUMAN_VALIDATED_FROZEN",
        "selection_seed": 7,
        "gold_changed_files_used": False,
        "human_reviewers": ["reviewer"],
        "tasks": [
            {
                "instance_id": value,
                "ambiguous_specification": {
                    "human_validation": {"status": "APPROVED", "solvable": True}
                },
            }
            for value in ambiguity
        ],
    }
    feasibility = {
        "status": "PASS",
        "task_count": 100,
        "available_count": 100,
        "unavailable_count": 0,
        "task_manifest_sha256": "candidate-hash",
    }
    acquisition = {
        "status": "PASS",
        "passed": True,
        "expected_images": 100,
        "artifact_images": 100,
        "docker_tags_verified": 100,
        "errors": [],
        "feasibility_manifest_sha256": "feasibility-hash",
    }
    precision = {
        "status": "ADEQUATE_WITH_LIMITATIONS",
        "checks": {"tasks": True, "precision": True},
        "inputs": {"task_manifest_sha256": "candidate-hash"},
        "limitations": ["cluster count"],
    }
    return candidate, conditions, feasibility, acquisition, precision


def test_all_evidence_freezes_task_manifest() -> None:
    frozen = freeze_manifest(
        *_payloads(),
        candidate_sha256="candidate-hash",
        feasibility_sha256="feasibility-hash",
    )

    assert frozen["status"] == "FROZEN"
    assert frozen["freeze_evidence"]["condition_reviewers"] == ["reviewer"]
    assert len(frozen["tasks"]) == 100


def test_image_mismatch_refuses_freeze() -> None:
    candidate, conditions, feasibility, acquisition, precision = _payloads()
    acquisition["docker_tags_verified"] = 99

    with pytest.raises(ValueError, match="acquisition"):
        freeze_manifest(
            candidate,
            conditions,
            feasibility,
            acquisition,
            precision,
            candidate_sha256="candidate-hash",
            feasibility_sha256="feasibility-hash",
        )
