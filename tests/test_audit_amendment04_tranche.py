from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.audit_amendment04_tranche as module


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _base(*, valid: int = 144) -> dict[str, object]:
    run_ids = [*(f"mini-{index:03d}" for index in range(143)), "agentless"]
    return {
        "status": "PASS",
        "accounting": {
            "valid": valid,
            "resolved_success": 1,
            "valid_agent_failure": valid - 1,
            "infrastructure_or_trace_failure": 0,
            "partial_or_aborted": 0,
        },
        "acceptance_checks": {"all_cells_terminal_and_valid": True},
        "coverage": {},
        "duplicate_detection": {},
        "runtime_storage": {},
        "secret_scan": {},
        "cells": [{"run_id": run_id, "passed": True} for run_id in run_ids],
    }


def _fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    plan = tmp_path / "plan.json"
    protocol = tmp_path / "protocol.json"
    runs = tmp_path / "runs"
    cells = [
        *(
            {"run_id": f"mini-{index:03d}", "agent_id": "mini_swe_agent"}
            for index in range(143)
        ),
        {"run_id": "agentless", "agent_id": "agentless"},
    ]
    _write(
        plan,
        {
            "cells": cells,
            "tranche_selection": {"run_ids": [row["run_id"] for row in cells]},
        },
    )
    _write(
        protocol,
        {
            "status": "FROZEN",
            "agentless_staged_context_guard": {
                "comparison": "serialized_input_tokens <= 12000"
            },
        },
    )
    _write(
        runs / "agentless" / "run_record.json",
        {"status": "agent_failure", "agentless_context_guard": {"amendment": "04"}},
    )
    guard = [
        {"event": "request_guard_decision", "phase": "localization_screen", "allowed": True},
        {
            "event": "request_guard_decision",
            "phase": "downstream",
            "allowed": True,
            "input_tokens": 11000,
        },
    ]
    guard_path = runs / "agentless" / "agentless_context_guard.jsonl"
    guard_path.write_text("\n".join(json.dumps(row) for row in guard) + "\n", encoding="utf-8")
    return plan, protocol, runs


def test_passes_only_with_valid_guard_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, protocol, runs = _fixtures(tmp_path)
    monkeypatch.setattr(module, "audit_balanced", lambda *_: _base())
    result = module.audit_amendment04(plan_path=plan, protocol_path=protocol, runs_root=runs)
    assert result["status"] == "PASS"
    assert result["acceptance_checks"]["amendment04_selection_integrity"] is True
    guard = result["amendment04_guard"]
    assert guard["cell_level"]["stage1_localization_cells"] == 1
    assert guard["cell_level"]["downstream_continue_cells"] == 1
    assert guard["event_level"]["stage1_localization_attempts"] == 1
    assert guard["event_level"]["downstream_continue_decisions"] == 1


def test_fails_closed_on_guard_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, protocol, runs = _fixtures(tmp_path)
    guard_path = runs / "agentless" / "agentless_context_guard.jsonl"
    rows = [json.loads(row) for row in guard_path.read_text(encoding="utf-8").splitlines()]
    rows[-1]["allowed"] = False
    guard_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(module, "audit_balanced", lambda *_: _base())
    result = module.audit_amendment04(plan_path=plan, protocol_path=protocol, runs_root=runs)
    assert result["status"] == "FAIL"
    assert result["acceptance_checks"]["zero_ungoverned_guard_stops"] is False
    assert result["amendment04_guard"]["cell_level"][
        "stop_before_downstream_context_cells"
    ] == 1
    assert result["amendment04_guard"]["provisional_stops_requiring_governance"] == [
        "agentless"
    ]


def test_accepts_frozen_single_condition_tranche(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, protocol, runs = _fixtures(tmp_path)
    payload = json.loads(plan.read_text(encoding="utf-8"))
    payload["tranche_selection"]["conditions"] = ["clean"]
    for row in payload["cells"]:
        row["condition"] = "clean"
    _write(plan, payload)
    base = _base()
    base["acceptance_checks"] = {
        "declared_conditions_match": True,
        "all_requested_cells_valid": True,
        "all_cell_contracts_pass": True,
    }
    monkeypatch.setattr(module, "audit_balanced", lambda *_: base)

    result = module.audit_amendment04(plan_path=plan, protocol_path=protocol, runs_root=runs)

    assert result["status"] == "PASS"
    assert result["acceptance_checks"]["declared_conditions_match"] is True
