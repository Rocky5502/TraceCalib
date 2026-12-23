from __future__ import annotations

import pytest

from scripts.audit_rq3_action_hooks import audit
from scripts.run_rq3_paired_smoke import validate_manifest


def test_action_audit_preserves_agentless_replan_unsupported() -> None:
    result = audit()
    assert result["status"] == "PASS"
    assert result["agentless_replan"] == "UNSUPPORTED"


def test_smoke_runner_refuses_blocked_manifest() -> None:
    manifest = {
        "cells": [
            {
                "agent_id": "agentless",
                "action": "replan",
                "execution_required": True,
                "launchable": False,
            }
        ]
    }
    assert validate_manifest(manifest)["status"] == "BLOCKED"


def test_smoke_runner_rejects_launchable_agentless_replan() -> None:
    manifest = {
        "cells": [
            {
                "agent_id": "agentless",
                "action": "replan",
                "execution_required": True,
                "launchable": True,
            }
        ]
    }
    with pytest.raises(ValueError, match="must remain unsupported"):
        validate_manifest(manifest)
