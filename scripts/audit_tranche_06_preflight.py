"""Audit the frozen Tranche-06 Agentless screen without opening outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_audit(plan: dict[str, Any], screen: dict[str, Any]) -> dict[str, Any]:
    cells = plan["cells"]
    agentless = [cell for cell in cells if cell["agent_id"] == "agentless"]
    mini = [cell for cell in cells if cell["agent_id"] == "mini_swe_agent"]
    screen_cells = screen["cells"]
    feasible = [cell for cell in screen_cells if cell["feasible"]]
    if len(screen_cells) != len(agentless):
        raise ValueError("Screen does not cover every selected Agentless cell")
    if screen.get("outcome_independent") is not True:
        raise ValueError("Screen is not outcome-independent")
    unresolved = len(agentless) - len(feasible)
    status = "READY" if unresolved == 0 else "BLOCKED"
    return {
        "schema_version": 1,
        "audit_id": "swebench-core-v1.5-tranche-06-preflight",
        "status": status,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "outcome_independent": True,
        "requested_cells": len(cells),
        "mini_swe_agent_cells": len(mini),
        "agentless_cells": len(agentless),
        "agentless_direct_feasible": len(feasible),
        "agentless_deterministic_replacement_selected": 0,
        "agentless_governed_exclusions": 0,
        "agentless_unresolved": unresolved,
        "unresolved_task_condition_specifications": screen["summary"][
            "infeasible_task_condition_specifications"
        ],
        "launch_permitted": status == "READY",
        "blockers": (
            []
            if status == "READY"
            else [
                "Every selected Agentless cell fails the corrected frozen context screen.",
                "The frozen same-repository replacement hierarchy has not been exhausted for "
                "these task-condition specifications.",
                "Launching only mini-SWE-agent would violate the balanced six-pair tranche design.",
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--full-screen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    full_screen = _load(args.full_screen)
    audit = build_audit(_load(args.plan), _load(args.screen))
    audit["full_matrix_agentless_inventory"] = full_screen["summary"]
    audit["inputs"] = {
        args.plan.as_posix(): _sha256(args.plan),
        args.screen.as_posix(): _sha256(args.screen),
        args.full_screen.as_posix(): _sha256(args.full_screen),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    digest = _sha256(args.out)
    args.out.with_suffix(args.out.suffix + ".sha256").write_text(
        f"{digest}  {args.out.name}\n", encoding="utf-8"
    )
    print(json.dumps({"status": audit["status"], "sha256": digest}))


if __name__ == "__main__":
    main()
