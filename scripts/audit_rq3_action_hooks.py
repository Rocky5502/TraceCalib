"""Audit RQ3 action-hook dispatch without model inference or outcomes."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.control.action_hooks import AgentlessActionCallbacks, execute_agentless_action
from tracecalib.control.rq3 import Action, ActionDirective


def audit() -> dict[str, Any]:
    calls: list[str] = []
    callbacks = AgentlessActionCallbacks(
        rerun_localization=lambda _: calls.append("localization"),
        rerun_repair=lambda _: calls.append("repair"),
        run_observed_public_test=lambda: calls.append("public_test"),
    )
    rows = []
    for action in Action:
        directive = ActionDirective(
            action,
            None,
            f"audit {action.value}",
            requires_test_failure=action is Action.TEST_FAILURE_REPAIR,
        )
        result = execute_agentless_action(
            callbacks,
            directive,
            observed_test_failure="observed public failure"
            if directive.requires_test_failure
            else None,
        )
        rows.append(asdict(result))
    replan = next(row for row in rows if row["action"] == Action.REPLAN)
    passed = replan["status"] == "UNSUPPORTED" and all(
        row["status"] != "UNSUPPORTED" or row["action"] == Action.REPLAN for row in rows
    )
    return {
        "schema_version": 1,
        "status": "PASS" if passed else "FAIL",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_inference_performed": False,
        "outcomes_opened": False,
        "agentless_replan": "UNSUPPORTED",
        "agentless_actions": rows,
        "dispatch_calls": calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = audit()
    args.out.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"]}))


if __name__ == "__main__":
    main()
