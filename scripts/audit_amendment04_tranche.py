"""Audit the prospective Amendment-04 tranche and freeze accounting only on PASS."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.audit_balanced_tranche import audit as audit_balanced


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guard_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def audit_amendment04(
    *, plan_path: Path, protocol_path: Path, runs_root: Path
) -> dict[str, Any]:
    plan = _load(plan_path)
    protocol = _load(protocol_path)
    base = audit_balanced(plan_path, runs_root)
    tranche = plan.get("tranche_selection") or {}
    selected_ids = [str(value) for value in tranche.get("run_ids") or []]
    expected_positions = int(tranche.get("requested_cells") or len(selected_ids))
    by_id = {str(row["run_id"]): row for row in plan.get("cells") or []}
    selected = [by_id[run_id] for run_id in selected_ids if run_id in by_id]
    records: dict[str, dict[str, Any]] = {}
    for cell in selected:
        run_id = str(cell["run_id"])
        record_path = runs_root / run_id / "run_record.json"
        if record_path.is_file():
            records[run_id] = _load(record_path)
    agentless = [row for row in selected if row["agent_id"] == "agentless"]
    stage1_attempts = 0
    stage1_cells: set[str] = set()
    downstream_continue_events = 0
    downstream_stop_events = 0
    downstream_continue_cells: set[str] = set()
    downstream_stop_cells: set[str] = set()
    false_feasible: list[dict[str, Any]] = []
    implementation_failures: list[str] = []
    provisional_stops: list[str] = []
    decision_counts: Counter[str] = Counter()
    for cell in agentless:
        run_id = str(cell["run_id"])
        run_dir = runs_root / run_id
        record = records.get(run_id, {})
        events = _guard_events(run_dir / "agentless_context_guard.jsonl")
        decisions = [row for row in events if row.get("event") == "request_guard_decision"]
        stage1 = [row for row in decisions if row.get("phase") == "localization_screen"]
        downstream = [row for row in decisions if row.get("phase") == "downstream"]
        stage1_attempts += len(stage1)
        if stage1:
            stage1_cells.add(run_id)
        continued = [row for row in downstream if row.get("allowed") is True]
        stopped = [row for row in downstream if row.get("allowed") is False]
        downstream_continue_events += len(continued)
        downstream_stop_events += len(stopped)
        if continued:
            downstream_continue_cells.add(run_id)
        if stopped:
            downstream_stop_cells.add(run_id)
        decision_counts.update(
            "continue" if row.get("allowed") is True else "stop" for row in downstream
        )
        false_feasible.extend(
            {
                "run_id": run_id,
                "request_index": row.get("request_index"),
                "input_tokens": row.get("input_tokens"),
            }
            for row in continued
            if int(row.get("input_tokens", 0)) > 12_000
        )
        if stopped:
            provisional_stops.append(run_id)
        if record:
            metadata = record.get("agentless_context_guard") or {}
            if not events or metadata.get("amendment") != "04":
                implementation_failures.append(run_id)
            if record.get("status") == "infrastructure_failure_rerunnable" and any(
                term in str(record.get("infrastructure_reason") or "").lower()
                for term in ("context length", "maximum context", "too many tokens")
            ):
                false_feasible.append(
                    {"run_id": run_id, "reason": record.get("infrastructure_reason")}
                )

    inherited_replacements = [
        str(row["run_id"])
        for row in selected
        if "-replacement-" in str(row["run_id"]) or "-retry-" in str(row["run_id"])
    ]
    exclusion_candidates = [
        run_id
        for run_id, record in records.items()
        if record.get("status") == "protocol_exclusion"
        and (record.get("agentless_context_guard") or {}).get("technical_exclusion") is True
    ]
    governed_exclusions: list[str] = []
    for run_id in exclusion_candidates:
        record = records[run_id]
        guard = record.get("agentless_context_guard") or {}
        governance = guard.get("governance") or record.get("protocol_exclusion_governance") or {}
        if governance.get("status") in {
            "FROZEN_HIERARCHY_EXHAUSTED",
            "GOVERNED_TECHNICAL_EXCLUSION",
        }:
            governed_exclusions.append(run_id)
    provisional_exclusions = sorted(set(exclusion_candidates) - set(governed_exclusions))
    provisional_stops = sorted(set(provisional_stops) - set(governed_exclusions))
    base_checks = {
        key: value
        for key, value in base["acceptance_checks"].items()
        if key not in {"all_requested_cells_valid", "all_cell_contracts_pass"}
    }
    base_cells = {str(row["run_id"]): row for row in base["cells"]}
    nonexcluded_cells = [
        row for run_id, row in base_cells.items() if run_id not in exclusion_candidates
    ]
    checks = {
        **base_checks,
        "amendment04_selection_integrity": len(selected_ids) == expected_positions
        and len(selected) == expected_positions,
        "amendment04_protocol_frozen": protocol.get("status") == "FROZEN"
        and protocol.get("agentless_staged_context_guard", {}).get("comparison")
        == "serialized_input_tokens <= 12000",
        "one_stage1_attempt_per_agentless_cell": stage1_attempts == len(agentless)
        and len(stage1_cells) == len(agentless),
        "zero_guard_false_feasible": not false_feasible,
        "zero_guard_implementation_failure": not implementation_failures,
        "zero_ungoverned_guard_stops": not provisional_stops,
        "all_technical_exclusions_governed": not provisional_exclusions,
        "all_execution_eligible_cells_valid": all(
            bool(row["passed"]) for row in nonexcluded_cells
        )
        and len(nonexcluded_cells) == len(selected) - len(exclusion_candidates),
        "valid_plus_governed_exclusions_equals_plan": int(base["accounting"]["valid"])
        + len(governed_exclusions)
        == len(selected),
    }
    valid = int(base["accounting"]["valid"])
    successes = int(base["accounting"]["resolved_success"])
    agent_failures = int(base["accounting"]["valid_agent_failure"])
    return {
        "schema_version": 1,
        "audit_id": (
            "swebench-core-v1.5-amendment-04-"
            f"{str(plan.get('tranche_id') or 'tranche').lower()}-acceptance"
        ),
        "status": "PASS" if all(checks.values()) else "FAIL",
        "frozen": all(checks.values()),
        "accounting": {
            "planned_positions": len(selected),
            "execution_eligible_cells": len(selected) - len(exclusion_candidates),
            "valid_cells": valid,
            "resolved_successes": successes,
            "valid_agent_failures": agent_failures,
            "inherited_governed_replacement_positions": len(inherited_replacements),
            "amendment04_replacements": 0,
            "governed_technical_exclusions": len(governed_exclusions),
            "provisional_technical_exclusions": len(provisional_exclusions),
            "infrastructure_failures": int(
                base["accounting"]["infrastructure_or_trace_failure"]
            )
            - len(exclusion_candidates),
            "partial_or_aborted": int(base["accounting"]["partial_or_aborted"]),
        },
        "amendment04_guard": {
            "agentless_cells": len(agentless),
            "cell_level": {
                "stage1_localization_cells": len(stage1_cells),
                "downstream_continue_cells": len(downstream_continue_cells),
                "downstream_continue_only_cells": len(
                    downstream_continue_cells - downstream_stop_cells
                ),
                "stop_before_downstream_context_cells": len(downstream_stop_cells),
                "stage1_only_no_downstream_decision_cells": len(
                    stage1_cells - downstream_continue_cells - downstream_stop_cells
                ),
            },
            "event_level": {
                "stage1_localization_attempts": stage1_attempts,
                "downstream_continue_decisions": downstream_continue_events,
                "downstream_stop_decisions": downstream_stop_events,
                "downstream_decision_counts": dict(decision_counts),
            },
            "provisional_stops_requiring_governance": provisional_stops,
            "governed_exclusion_run_ids": governed_exclusions,
            "provisional_exclusion_run_ids": provisional_exclusions,
            "false_feasible_events": false_feasible,
            "implementation_failures": implementation_failures,
        },
        "coverage": base["coverage"],
        "duplicate_detection": base["duplicate_detection"],
        "runtime_storage": base["runtime_storage"],
        "secret_scan": base["secret_scan"],
        "acceptance_checks": checks,
        "cells": base["cells"],
        "inputs": {
            plan_path.as_posix(): _sha256(plan_path),
            protocol_path.as_posix(): _sha256(protocol_path),
        },
        "publication_eligible": False,
        "note": "This tranche audit is progress accounting, not an RQ1-RQ5 result.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior-accounting", type=Path)
    parser.add_argument("--accounting-out", type=Path)
    args = parser.parse_args()
    result = audit_amendment04(
        plan_path=args.plan, protocol_path=args.protocol, runs_root=args.runs
    )
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite acceptance audit: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if result["status"] == "PASS":
        args.out.with_suffix(".json.sha256").write_text(
            f"{_sha256(args.out)}  {args.out.name}\n", encoding="utf-8"
        )
        if args.prior_accounting and args.accounting_out:
            if args.accounting_out.exists():
                raise FileExistsError(f"Refusing to overwrite accounting: {args.accounting_out}")
            prior = _load(args.prior_accounting)
            current = result["accounting"]
            accepted = int(prior["accepted_valid_observations"]) + int(
                current["valid_cells"]
            )
            exclusions = int(prior["governed_technical_exclusions"]) + int(
                current["governed_technical_exclusions"]
            )
            accounting = {
                "schema_version": 1,
                "status": "FROZEN_PROGRESS_ACCOUNTING",
                "planned_positions": 1440,
                "accepted_valid_observations": accepted,
                "governed_technical_exclusions": exclusions,
                "pending_positions": 1440 - accepted - exclusions,
                "resolved_successes": int(prior["resolved_successes"])
                + int(current["resolved_successes"]),
                "valid_agent_failures": int(prior["valid_agent_failures"])
                + int(current["valid_agent_failures"]),
                "unresolved_infrastructure_failures": 0,
                "partial_or_aborted": 0,
                "acceptance_audit_path": args.out.as_posix(),
                "acceptance_audit_sha256": _sha256(args.out),
            }
            args.accounting_out.parent.mkdir(parents=True, exist_ok=True)
            args.accounting_out.write_text(
                json.dumps(accounting, indent=2) + "\n", encoding="utf-8"
            )
            args.accounting_out.with_suffix(".json.sha256").write_text(
                f"{_sha256(args.accounting_out)}  {args.accounting_out.name}\n",
                encoding="utf-8",
            )
    print(json.dumps({"status": result["status"], **result["accounting"]}))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
