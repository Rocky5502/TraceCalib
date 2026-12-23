from __future__ import annotations

import pytest

from scripts.reaudit_tranche_05_with_governed_exclusion import RUN_ID, governed_acceptance


def _cell(run_id: str, *, valid: bool, resolved: bool | None) -> dict[str, object]:
    return {
        "run_id": run_id,
        "model_key": "qwen3_8b",
        "agent_id": "agentless",
        "condition": "clean",
        "status": "completed_valid_agent_failure" if valid else "failed_infrastructure",
        "valid": valid,
        "resolved": resolved,
        "feature_rows": 4 if valid else 0,
    }


def _fixtures() -> tuple[dict[str, object], dict[str, object]]:
    eligible = [_cell(f"run-{index}", valid=True, resolved=False) for index in range(143)]
    for index, cell in enumerate(eligible):
        cell["model_key"] = ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")[index % 3]
        cell["agent_id"] = ("agentless", "mini_swe_agent")[(index // 3) % 2]
        cell["condition"] = ("clean", "ambiguous_specification", "retrieval_degradation")[index % 3]
    audit = {
        "tranche_kind": "balanced_progressive_144",
        "accounting": {"requested": 144},
        "cells": [*eligible, _cell(RUN_ID, valid=False, resolved=None)],
        "duplicate_detection": {"plan_run_ids": [], "record_run_ids": []},
        "acceptance_checks": {"leakage_checks_pass": True, "secret_scan_pass": True},
    }
    amendment = {
        "status": "FROZEN",
        "frozen": True,
        "exclusions": [{"planned_run_id": RUN_ID}],
        "sensitivity_analysis": {},
    }
    return audit, amendment


def test_governed_acceptance_counts_143_valid_plus_one_exclusion() -> None:
    audit, amendment = _fixtures()
    result = governed_acceptance(audit, amendment)

    assert result["status"] == "PASS_WITH_GOVERNED_TECHNICAL_EXCLUSION"
    assert result["accounting"]["planned_positions"] == 144
    assert result["accounting"]["accepted_valid_observations"] == 143
    assert result["accounting"]["governed_technical_exclusions"] == 1
    assert result["accounting"]["unresolved_infrastructure_failure"] == 0


def test_governed_acceptance_rejects_an_invalid_execution_eligible_cell() -> None:
    audit, amendment = _fixtures()
    audit["cells"][0]["valid"] = False

    with pytest.raises(ValueError, match="execution-eligible"):
        governed_acceptance(audit, amendment)
