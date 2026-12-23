from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECOVERY_AUDIT = ROOT / (
    "artifacts/rq3/action_smokes/"
    "rq3-live-mini_swe_agent-replan-format-recovery-v1/audit.json"
)
TERMINAL = ROOT / "artifacts/rq3/action_smokes/terminal_disposition.json"
SOURCE = ROOT / (
    "artifacts/runs/"
    "study-mistral-7b-instruct-v03-mini-swe-agent-clean-seed-20260827-"
    "pytest-dev-pytest-5631/run_record.json"
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_authorized_recovery_is_terminal_and_non_result() -> None:
    audit = _load(RECOVERY_AUDIT)
    assert audit["status"] == "FAIL_STOP"
    assert audit["recovery_model_calls_executed"] == 1
    assert audit["recovery_usage"]["n_actions"] == 2
    assert audit["action_executions"] == 0
    assert audit["public_tests_executed"] == 0
    assert audit["counts_as_intervention_result"] is False
    assert audit["further_retry_permitted"] is False
    assert audit["sealed_test_outcomes_used"] is False
    assert audit["gold_or_hidden_data_used"] is False


def test_terminal_disposition_preserves_scientific_boundary() -> None:
    terminal = _load(TERMINAL)
    assert terminal["status"] == "FAIL_CLOSED_NOT_ESTIMABLE"
    assert terminal["intervention_cells_launched"] == 0
    assert terminal["matched_budget_effects_estimable"] is False
    assert terminal["rq3_hypothesis_disposition"] == "UNTESTED"
    assert terminal["further_retry_permitted"] is False
    assert terminal["sealed_test_outputs_modified"] is False
    assert terminal["combined_mini_swe_accounting"] == {
        "model_calls": 2,
        "input_tokens": 17868,
        "output_tokens": 285,
        "actions_executed": 0,
        "public_tests_executed": 0,
    }


def test_immutable_cal_source_hash_is_unchanged() -> None:
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == (
        "e046bd2d885c956bca105cf5a07604e798ace6f5baf344831eb7ec2554434817"
    )
