from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def validate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from grade_rq3_v2_candidate import validate_verdict

    return validate_verdict


def test_verified_reward_requires_consistency_with_both_sets(validate) -> None:
    config = {"fail_to_pass": "['regression']", "pass_to_pass": ["existing"]}
    tests = [{"name": "regression", "status": "PASSED"}, {"name": "existing", "status": "PASSED"}]
    assert validate(config, {"tests": tests}, "1", "RESULT: PASSED")["resolved"] is True
    tests[1]["status"] = "FAILED"
    assert validate(config, {"tests": tests}, "0", "RESULT: FAILED")["resolved"] is False
    with pytest.raises(ValueError, match="disagree"):
        validate(config, {"tests": tests}, "1", "RESULT: PASSED")


def test_incomplete_record_is_never_scored_as_agent_failure(validate) -> None:
    config = {"fail_to_pass": ["regression"], "pass_to_pass": ["existing"]}
    tests = [{"name": "regression", "status": "FAILED"}]
    with pytest.raises(ValueError, match="Incomplete required-test census"):
        validate(config, {"tests": tests}, "0", "RESULT: FAILED")
    tests.append({"name": "existing", "status": "PASSED"})
    with pytest.raises(ValueError, match="disagree"):
        validate(config, {"tests": tests}, "0", "ERROR: verifier aborted")
