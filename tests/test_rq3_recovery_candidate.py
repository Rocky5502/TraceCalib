from __future__ import annotations

import json
from pathlib import Path

CANDIDATE = Path(
    "artifacts/protocol_amendments/rq3-mini-format-recovery-candidate-v1.json"
)


def _candidate() -> dict:
    return json.loads(CANDIDATE.read_text(encoding="utf-8"))


def test_recovery_candidate_is_non_executable_without_authorization() -> None:
    candidate = _candidate()
    assert candidate["status"] == "PROSPECTIVE_CANDIDATE_NOT_AUTHORIZED"
    assert candidate["authorized"] is False
    assert candidate["executed"] is False
    assert "Explicit study-owner authorization" in candidate["activation_gate"]


def test_recovery_candidate_is_bounded_and_outcome_blind() -> None:
    candidate = _candidate()
    trigger = candidate["trigger"]
    recovery = candidate["proposed_recovery"]
    invariants = candidate["unchanged_invariants"]
    assert trigger["outcome_information_used"] is False
    assert trigger["existing_actions_executed"] == 0
    assert recovery["additional_live_model_calls_max"] == 1
    assert recovery["action_executions_max"] == 1
    assert recovery["public_tests_max"] == 0
    assert recovery["network_access"] == "none"
    assert invariants["sealed_test_retuning"] is False
    assert invariants["rq2_predictions_modified"] is False
    assert invariants["agentless_context_guard_bypassed"] is False


def test_recovery_candidate_preserves_frozen_identities() -> None:
    bindings = _candidate()["immutable_bindings"]
    assert bindings["source_partition"] == "calibration"
    assert bindings["model_id"] == "mistralai/Mistral-7B-Instruct-v0.3"
    assert bindings["model_revision"] == "c170c708c41dac9275d15a8fff4eca08d52bab71"
    assert bindings["source_run_record_sha256"] == (
        "e046bd2d885c956bca105cf5a07604e798ace6f5baf344831eb7ec2554434817"
    )
    assert bindings["failed_attempt_audit_sha256"] == (
        "e026f12b4ae5c7f328616d21313e739dbd644cd65b9944c1bde91355e157da13"
    )
