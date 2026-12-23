from __future__ import annotations

import json

import pytest

from scripts.freeze_protocol import candidate_blockers, protocol_status

GEMMA_REVISION = "96b6f1eccf38110c56df3a15bffe176da04bfd80"


def _write_passing_gemma_smoke(artifacts) -> None:
    (artifacts / "gemma_smoke.json").write_text(
        json.dumps({"status": "PASS", "revision": GEMMA_REVISION}), encoding="utf-8"
    )


def _write_passing_feature_audit(artifacts) -> None:
    (artifacts / "feature_contract_audit.json").write_text(
        json.dumps({"status": "READY"}), encoding="utf-8"
    )


def test_candidate_blockers_follow_artifact_state(tmp_path, monkeypatch) -> None:
    artifacts = tmp_path / "artifacts"
    frozen = artifacts / "frozen"
    frozen.mkdir(parents=True)
    (artifacts / "study_condition_manifest.candidate.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {"ambiguous_specification": {"human_validation": {"status": "APPROVED"}}},
                    {"ambiguous_specification": {"human_validation": {"status": "PENDING"}}},
                ]
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "model_download_status.json").write_text(
        json.dumps({"status": "COMPLETE"}), encoding="utf-8"
    )
    _write_passing_gemma_smoke(artifacts)
    _write_passing_feature_audit(artifacts)
    (frozen / "aidev_review_packet_plan.json").write_text(
        json.dumps({"status": "PACKETS_BUILT_LABELS_PENDING"}), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    blockers = candidate_blockers()

    assert blockers == [
        "1 new ambiguity candidates require named human solvability review.",
        "RQ4 actor and uncertainty annotations remain unlabeled.",
    ]


def test_candidate_blockers_prefer_frozen_condition_manifest(tmp_path, monkeypatch) -> None:
    artifacts = tmp_path / "artifacts"
    frozen = artifacts / "frozen"
    frozen.mkdir(parents=True)
    pending = {
        "tasks": [
            {"ambiguous_specification": {"human_validation": {"status": "PENDING"}}}
        ]
    }
    approved = {
        "tasks": [
            {"ambiguous_specification": {"human_validation": {"status": "APPROVED"}}}
        ]
    }
    (artifacts / "study_condition_manifest.candidate.json").write_text(
        json.dumps(pending), encoding="utf-8"
    )
    (artifacts / "study_condition_manifest.json").write_text(
        json.dumps(approved), encoding="utf-8"
    )
    (artifacts / "model_download_status.json").write_text(
        json.dumps({"status": "COMPLETE"}), encoding="utf-8"
    )
    _write_passing_gemma_smoke(artifacts)
    _write_passing_feature_audit(artifacts)
    (frozen / "aidev_review_packet_plan.json").write_text(
        json.dumps({"status": "COMPLETE"}), encoding="utf-8"
    )
    (frozen / "aidev_annotation_manifest.json").write_text(
        json.dumps({"status": "HUMAN_LABELS_FROZEN"}), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    assert candidate_blockers() == []


def test_swebench_core_scope_does_not_depend_on_rq4_labels(
    tmp_path, monkeypatch
) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "study_condition_manifest.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "ambiguous_specification": {
                            "human_validation": {"status": "APPROVED"}
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "model_download_status.json").write_text(
        json.dumps({"status": "COMPLETE"}), encoding="utf-8"
    )
    _write_passing_gemma_smoke(artifacts)
    _write_passing_feature_audit(artifacts)
    monkeypatch.chdir(tmp_path)

    assert candidate_blockers("swebench-core") == []
    assert candidate_blockers("rq4") == [
        "RQ4 actor and uncertainty annotations remain unlabeled."
    ]


def test_final_freeze_refuses_remaining_blockers() -> None:
    with pytest.raises(ValueError, match="cannot be frozen"):
        protocol_status("protocol-v1", ["labels pending"])


def test_candidate_blockers_require_gemma_smoke(tmp_path, monkeypatch) -> None:
    artifacts = tmp_path / "artifacts"
    frozen = artifacts / "frozen"
    frozen.mkdir(parents=True)
    (artifacts / "study_condition_manifest.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "ambiguous_specification": {
                            "human_validation": {"status": "APPROVED"}
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (artifacts / "model_download_status.json").write_text(
        json.dumps({"status": "COMPLETE"}), encoding="utf-8"
    )
    (frozen / "aidev_annotation_manifest.json").write_text(
        json.dumps({"status": "HUMAN_LABELS_FROZEN"}), encoding="utf-8"
    )
    _write_passing_feature_audit(artifacts)
    monkeypatch.chdir(tmp_path)

    assert candidate_blockers() == [
        "Gemma exact-revision local inference smoke is incomplete."
    ]


def test_final_freeze_succeeds_only_without_blockers() -> None:
    assert protocol_status("protocol-v1", []) == "FROZEN"
