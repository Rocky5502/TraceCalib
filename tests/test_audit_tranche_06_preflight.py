from __future__ import annotations

from scripts.audit_tranche_06_preflight import build_audit


def test_blocks_when_selected_agentless_cells_are_infeasible() -> None:
    plan = {
        "cells": [
            {"agent_id": "mini_swe_agent"},
            {"agent_id": "agentless"},
        ]
    }
    screen = {
        "outcome_independent": True,
        "summary": {"infeasible_task_condition_specifications": 1},
        "cells": [{"feasible": False}],
    }
    audit = build_audit(plan, screen)
    assert audit["status"] == "BLOCKED"
    assert audit["agentless_unresolved"] == 1
    assert audit["launch_permitted"] is False


def test_ready_only_when_every_selected_agentless_cell_is_feasible() -> None:
    plan = {"cells": [{"agent_id": "agentless"}]}
    screen = {
        "outcome_independent": True,
        "summary": {"infeasible_task_condition_specifications": 0},
        "cells": [{"feasible": True}],
    }
    assert build_audit(plan, screen)["status"] == "READY"
