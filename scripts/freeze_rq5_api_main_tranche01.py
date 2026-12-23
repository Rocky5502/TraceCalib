"""Freeze the first balanced 24-cell RQ5 API MAIN tranche without executing it."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FAMILIES = ("anthropic", "deepseek", "google", "openai")
AGENTS = ("agentless", "mini_swe_agent")
CONDITIONS = ("ambiguous_specification", "clean", "retrieval_degradation")
EXPECTED_COMBINATIONS = {
    (family, agent, condition)
    for family in FAMILIES
    for agent in AGENTS
    for condition in CONDITIONS
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def freeze_tranche(
    protocol: dict[str, Any],
    authorization: dict[str, Any],
    agentless_smoke: dict[str, Any],
    core_accounting: dict[str, Any],
    sealed_test_authorization: dict[str, Any],
    secret_scan: dict[str, Any],
    budget: dict[str, Any],
    *,
    protocol_sha256: str,
) -> dict[str, Any]:
    if protocol.get("status") != "FROZEN_READY_NOT_LAUNCHED_TEST_SEALED":
        raise ValueError("RQ5 API MAIN protocol is not frozen-ready")
    if protocol.get("total_cells") != 912 or len(protocol.get("cells") or []) != 912:
        raise ValueError("RQ5 API MAIN protocol must contain exactly 912 cells")
    if authorization.get("protocol_sha256") != protocol_sha256:
        raise ValueError("RQ5 API MAIN authorization does not bind this protocol hash")
    if authorization.get("authorized_cells") != 912:
        raise ValueError("RQ5 API MAIN authorization does not cover all frozen cells")
    if authorization.get("execution_policy") != (
        "staged bounded tranches with acceptance audit before scaling"
    ):
        raise ValueError("RQ5 API MAIN staged execution policy is missing")
    if agentless_smoke.get("status") != "PASS" or agentless_smoke.get("families_passed") != 4:
        raise ValueError("four-family Agentless API smoke has not passed")
    if agentless_smoke.get("test_partition_accessed") is not False:
        raise ValueError("Agentless smoke unexpectedly accessed TEST")
    counts = core_accounting.get("dispositions") or {}
    partitions = core_accounting.get("accepted_valid_detail") or {}
    if (
        counts.get("accepted_valid") != 966
        or counts.get("governed_technical_exclusion") != 43
        or counts.get("not_required_after_population_stopping_rule") != 431
    ):
        raise ValueError("final core accounting does not match the frozen 1,440-cell census")
    if partitions.get("train") != 585 or partitions.get("calibration") != 238:
        raise ValueError("core TRAIN/CAL population gate is not satisfied")
    if sealed_test_authorization.get("authorization_text") != (
        "I authorize the one-time sealed TEST evaluation under the frozen TraceCalib-SE protocol."
    ):
        raise ValueError("sealed TEST authorization is absent or altered")
    if secret_scan.get("passed") is not True or secret_scan.get("finding_count") != 0:
        raise ValueError("repository secret scan must pass immediately before tranche freeze")
    global_ceiling = float((budget.get("totals") or {}).get("reserved_budget_cny", -1))
    if global_ceiling != 424.96:
        raise ValueError("RQ5 API global cost ceiling differs from the frozen budget")

    primary = [cell for cell in protocol["cells"] if cell.get("slice") == "primary"]
    first_task = sorted({str(cell["instance_id"]) for cell in primary})[0]
    cells = [cell for cell in primary if str(cell["instance_id"]) == first_task]
    combinations = {
        (str(cell["family"]), str(cell["agent"]), str(cell["condition"])) for cell in cells
    }
    if len(cells) != 24 or combinations != EXPECTED_COMBINATIONS:
        raise ValueError("first task does not yield one balanced 24-cell tranche")
    if len({str(cell["run_id"]) for cell in cells}) != 24:
        raise ValueError("duplicate run IDs in RQ5 API tranche 01")
    if any(float(cell["temperature"]) != 0.0 or int(cell["replicate"]) != 0 for cell in cells):
        raise ValueError("tranche cells differ from the frozen primary settings")

    ordered = sorted(
        cells,
        key=lambda cell: (cell["family"], cell["agent"], cell["condition"]),
    )
    return {
        "schema_version": "rq5-api-main-tranche-v1",
        "tranche_id": "rq5-api-main-tranche-01-balanced-24",
        "status": "FROZEN_READY_NOT_LAUNCHED",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "selection_rule": "first lexicographically sorted primary task; outcome blind",
        "instance_id": first_task,
        "cell_count": 24,
        "families": list(FAMILIES),
        "agents": list(AGENTS),
        "conditions": list(CONDITIONS),
        "main_cells_executed_during_freeze": 0,
        "test_outcomes_read_during_freeze": False,
        "provider_failures_are_model_failures": False,
        "fallback_allowed": False,
        "cells": ordered,
        "acceptance_gate": {
            "all_24_terminal": True,
            "schema_valid": True,
            "trace_reconstructable": True,
            "four_uncertainty_checkpoints_present": True,
            "common_black_box_feature_contract_complete": True,
            "run_accounting_consistent": True,
            "duplicate_runs_absent": True,
            "provider_infrastructure_failures_separated": True,
            "token_cost_latency_provenance_complete": True,
            "secret_scan_passed": True,
            "scale_only_after_terminal_acceptance_pass": True,
        },
        "global_governance": {
            "authorized_cells": 912,
            "global_cost_ceiling_cny": global_ceiling,
            "cost_guard_before_every_request": True,
            "maximum_attempts": 3,
            "cross_provider_fallback": "forbidden",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--agentless-smoke", type=Path, required=True)
    parser.add_argument("--core-accounting", type=Path, required=True)
    parser.add_argument("--sealed-test-authorization", type=Path, required=True)
    parser.add_argument("--secret-scan", type=Path, required=True)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-out", type=Path, required=True)
    args = parser.parse_args()

    protocol_sha256 = _sha256(args.protocol)
    result = freeze_tranche(
        _load(args.protocol),
        _load(args.authorization),
        _load(args.agentless_smoke),
        _load(args.core_accounting),
        _load(args.sealed_test_authorization),
        _load(args.secret_scan),
        _load(args.budget),
        protocol_sha256=protocol_sha256,
    )
    result["input_hashes"] = {
        "protocol": protocol_sha256,
        "authorization": _sha256(args.authorization),
        "agentless_smoke": _sha256(args.agentless_smoke),
        "core_accounting": _sha256(args.core_accounting),
        "sealed_test_authorization": _sha256(args.sealed_test_authorization),
        "secret_scan": _sha256(args.secret_scan),
        "budget": _sha256(args.budget),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.sha256_out.parent.mkdir(parents=True, exist_ok=True)
    args.sha256_out.write_text(_sha256(args.out) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "tranche_id": result["tranche_id"],
                "cells": result["cell_count"],
                "instance_id": result["instance_id"],
            }
        )
    )


if __name__ == "__main__":
    main()
