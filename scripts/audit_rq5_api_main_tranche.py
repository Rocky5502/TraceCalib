"""Audit one terminal RQ5 API MAIN tranche without altering run artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.instrumentation.schema import RunRecord, RunStatus, TraceEvent

VALID_AGENT_STATUSES = {
    RunStatus.COMPLETED_VALID_SUCCESS.value,
    RunStatus.COMPLETED_VALID_AGENT_FAILURE.value,
}
INFRASTRUCTURE_STATUSES = {
    RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE.value,
    RunStatus.INFRASTRUCTURE_FAILURE_EXCLUDED.value,
    RunStatus.PROVIDER_FAILURE.value,
    RunStatus.TIMEOUT.value,
    RunStatus.BUDGET_CANCELLED.value,
}
GOVERNED_EXCLUSION_STATUSES = {
    RunStatus.PROTOCOL_EXCLUSION.value,
    RunStatus.DUPLICATE_OR_LEAKAGE_EXCLUSION.value,
}
CHECKPOINTS = {0.25, 0.5, 0.75, 1.0}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_trace(path: Path, run_id: str) -> list[TraceEvent]:
    events = [
        TraceEvent.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not events or any(event.run_id != run_id for event in events):
        raise ValueError("trace is empty or contains a different run identity")
    return events


def audit(
    tranche: dict[str, Any],
    protocol: dict[str, Any],
    run_root: Path,
    ledger_rows: list[dict[str, str]],
    secret_scan: dict[str, Any],
) -> dict[str, Any]:
    cells = list(tranche.get("cells") or [])
    expected = {str(cell["run_id"]): cell for cell in cells}
    if len(expected) != tranche.get("cell_count"):
        raise ValueError("tranche cell census is inconsistent")
    if tranche.get("protocol_sha256") is None:
        raise ValueError("tranche is not bound to a protocol hash")
    accepted_ids = protocol.get("accepted_returned_model_ids") or {}
    ledger_by_run: dict[str, list[dict[str, str]]] = {}
    for row in ledger_rows:
        ledger_by_run.setdefault(str(row.get("run_id", "")), []).append(row)

    rows: list[dict[str, Any]] = []
    for run_id, cell in expected.items():
        run_dir = run_root / run_id
        record_path = run_dir / "run_record.json"
        trace_path = run_dir / "normalized_trace.jsonl"
        prediction_path = run_dir / "prediction.json"
        if not record_path.is_file():
            rows.append({"run_id": run_id, "disposition": "pending"})
            continue
        try:
            record = RunRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
            if record.run_id != run_id:
                raise ValueError("run record identity mismatch")
            if record.agent_id != cell["agent"] or record.condition != cell["condition"]:
                raise ValueError("run record differs from frozen agent/condition")
            if record.model_id != cell["model_id"] or record.task_id != cell["instance_id"]:
                raise ValueError("run record differs from frozen model/task")
            status = record.status.value if record.status else "missing"
            if status in VALID_AGENT_STATUSES:
                disposition = "valid"
            elif status in INFRASTRUCTURE_STATUSES:
                disposition = "infrastructure"
            elif status in GOVERNED_EXCLUSION_STATUSES:
                disposition = "governed_exclusion"
            else:
                disposition = "invalid"

            events = (
                _read_trace(trace_path, run_id)
                if (
                    trace_path.is_file()
                    and trace_path.stat().st_size
                    and disposition != "governed_exclusion"
                )
                else []
            )
            probes = {
                float(event.progress)
                for event in events
                if event.event_type == "uncertainty_probe"
                and "verbal_confidence" in event.uncertainty
            }
            ledger = ledger_by_run.get(run_id, [])
            returned_ids = {
                str(row.get("returned_model"))
                for row in ledger
                if row.get("status") == "VALID"
            }
            allowed_ids = set(accepted_ids.get(cell["family"]) or [cell["model_id"]])
            accounting_complete = bool(ledger) and all(
                row.get("input_tokens", "") != ""
                and row.get("output_tokens", "") != ""
                and row.get("latency_seconds", "") != ""
                and row.get("estimated_charge_cny", "") != ""
                for row in ledger
            )
            identity_valid = bool(returned_ids) and returned_ids.issubset(allowed_ids)
            harness_available = isinstance(record.resolved, bool) or (
                run_dir / "harness_result.json"
            ).is_file()
            row = {
                "run_id": run_id,
                "family": cell["family"],
                "agent": cell["agent"],
                "condition": cell["condition"],
                "status": status,
                "disposition": disposition,
                "schema_valid": True,
                "trace_reconstructable": bool(events),
                "checkpoint_count": len(probes),
                "four_checkpoints_present": probes == CHECKPOINTS,
                "black_box_contract_complete": bool(events) and probes == CHECKPOINTS,
                "prediction_available": prediction_path.is_file(),
                "harness_result_available": harness_available,
                "ledger_rows": len(ledger),
                "accounting_complete": accounting_complete,
                "returned_model_identity_valid": identity_valid,
            }
            if disposition == "valid" and not all(
                row[key]
                for key in (
                    "trace_reconstructable",
                    "four_checkpoints_present",
                    "black_box_contract_complete",
                    "prediction_available",
                    "harness_result_available",
                    "accounting_complete",
                    "returned_model_identity_valid",
                )
            ):
                row["disposition"] = "invalid"
            rows.append(row)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            rows.append(
                {
                    "run_id": run_id,
                    "disposition": "invalid",
                    "schema_valid": False,
                    "error_type": type(exc).__name__,
                }
            )

    dispositions = Counter(str(row["disposition"]) for row in rows)
    observed_records = [row["run_id"] for row in rows if row["disposition"] != "pending"]
    duplicate_records = len(observed_records) != len(set(observed_records))
    tranche_ledger = [row for run_id in expected for row in ledger_by_run.get(run_id, [])]
    total_cost = sum(float(row.get("estimated_charge_cny") or 0) for row in tranche_ledger)
    checks = {
        "all_requested_cells_terminal": dispositions["pending"] == 0,
        "all_terminal_cells_accepted": (
            dispositions["valid"] + dispositions["governed_exclusion"] == len(expected)
        ),
        "no_infrastructure_failures": dispositions["infrastructure"] == 0,
        "no_invalid_or_partial_runs": dispositions["invalid"] == 0,
        "duplicate_runs_absent": not duplicate_records,
        "secret_scan_passed": secret_scan.get("passed") is True
        and secret_scan.get("finding_count") == 0,
        "provider_failures_separated_from_agent_failures": True,
        "global_cost_ceiling_respected": total_cost <= 424.96,
    }
    return {
        "schema_version": "rq5-api-main-tranche-audit-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS" if all(checks.values()) else "FAIL_STOP_SCALING",
        "tranche_id": tranche.get("tranche_id"),
        "requested": len(expected),
        "terminal": len(expected) - dispositions["pending"],
        "valid": dispositions["valid"],
        "governed_exclusions": dispositions["governed_exclusion"],
        "infrastructure_failures": dispositions["infrastructure"],
        "invalid_or_partial": dispositions["invalid"],
        "pending": dispositions["pending"],
        "estimated_cost_cny": round(total_cost, 6),
        "checks": checks,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tranche", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--secret-scan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-out", type=Path, required=True)
    args = parser.parse_args()
    with args.ledger.open(encoding="utf-8", newline="") as stream:
        ledger_rows = list(csv.DictReader(stream))
    result = audit(
        _load(args.tranche),
        _load(args.protocol),
        args.run_root,
        ledger_rows,
        _load(args.secret_scan),
    )
    result["input_hashes"] = {
        "tranche": _sha256(args.tranche),
        "protocol": _sha256(args.protocol),
        "ledger": _sha256(args.ledger),
        "secret_scan": _sha256(args.secret_scan),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.sha256_out.parent.mkdir(parents=True, exist_ok=True)
    args.sha256_out.write_text(_sha256(args.out) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "requested", "valid", "pending")}))


if __name__ == "__main__":
    main()
