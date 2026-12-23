from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_rq3_mini_format_recovery import (
    AUTHORIZATION_TEXT,
    CANDIDATE_SHA256,
    FORMAT_CONSTRAINT,
    GuardedEnvironment,
    RecoveryGuardError,
    validate_authorization,
)


class _Environment:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def execute(self, action: dict) -> dict:
        self.calls.append(action)
        return {"returncode": 0}


def test_committed_authorization_binds_candidate() -> None:
    authorization = validate_authorization(
        Path("artifacts/protocol_amendments/rq3-mini-format-recovery-authorized-v1.json")
    )
    assert authorization["candidate_sha256"] == CANDIDATE_SHA256
    assert authorization["authorization_text"] == AUTHORIZATION_TEXT


def test_authorization_rejects_scope_change(tmp_path: Path) -> None:
    authorization = json.loads(
        Path(
            "artifacts/protocol_amendments/rq3-mini-format-recovery-authorized-v1.json"
        ).read_text(encoding="utf-8")
    )
    authorization["scope"]["additional_live_model_calls_max"] = 2
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(authorization), encoding="utf-8")
    with pytest.raises(RecoveryGuardError, match="scope differs"):
        validate_authorization(path)


def test_environment_allows_one_non_test_action() -> None:
    delegate = _Environment()
    environment = GuardedEnvironment(delegate)
    environment.execute({"command": "sed -n '1,80p' src/example.py"})
    assert len(delegate.calls) == 1
    assert environment.action_executions == 1
    assert environment.command_sha256
    with pytest.raises(RecoveryGuardError, match="at most one action"):
        environment.execute({"command": "pwd"})


@pytest.mark.parametrize(
    "command",
    ["pytest -q", "python -m pytest tests", "python -m unittest", "tox -e py", "nox"],
)
def test_environment_blocks_public_tests(command: str) -> None:
    delegate = _Environment()
    environment = GuardedEnvironment(delegate)
    with pytest.raises(RecoveryGuardError, match="public-test"):
        environment.execute({"command": command})
    assert delegate.calls == []
    assert environment.action_executions == 0


def test_format_constraint_requires_one_named_block() -> None:
    assert "exactly one" in FORMAT_CONSTRAINT
    assert "```mswea_bash_command" in FORMAT_CONSTRAINT
    assert "no other fenced block" in FORMAT_CONSTRAINT
