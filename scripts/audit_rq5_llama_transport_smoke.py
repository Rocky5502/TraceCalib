from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.instrumentation.schema import RunRecord, TraceEvent


VALID_STATUSES = {"completed_valid_success", "completed_valid_agent_failure"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def audit_run(run_dir: Path) -> dict[str, Any]:
    record_path = run_dir / "run_record.json"
    trace_path = run_dir / "normalized_trace.jsonl"
    raw_record = _json(record_path)
    record = RunRecord.model_validate(raw_record)
    events = [
        TraceEvent.model_validate(json.loads(line))
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    response_events = [
        event
        for event in events
        if event.model_response_ref and not event.metadata.get("measurement_only")
    ]
    probes = [event for event in events if event.event_type == "uncertainty_probe"]
    attachment = raw_record.get("uncertainty_attachment") or {}
    expected = int(attachment.get("response_events", -1))
    schema_valid = bool(events)
    reconstructable = bool(response_events) and len(response_events) + len(probes) == expected
    checkpoints_complete = len(probes) == 4 and int(
        raw_record.get("confidence_probe_count") or 0
    ) == 4
    valid_terminal = str(record.status) in VALID_STATUSES
    guard_exclusion = (
        str(record.status) == "protocol_exclusion"
        and str(record.infrastructure_reason or "").startswith("AgentlessContextGuardExceeded:")
    )
    passed = valid_terminal and schema_valid and reconstructable and checkpoints_complete
    return {
        "run_id": record.run_id,
        "task_id": record.task_id,
        "agent_id": record.agent_id,
        "status": str(record.status),
        "infrastructure_reason": record.infrastructure_reason,
        "record_sha256": _sha256(record_path),
        "trace_sha256": _sha256(trace_path),
        "event_count": len(events),
        "response_event_count": len(response_events),
        "checkpoint_probe_count": len(probes),
        "checks": {
            "schema_valid": schema_valid,
            "reconstructable": reconstructable,
            "checkpoint_probes_complete": checkpoints_complete,
            "valid_terminal_status": valid_terminal,
            "governed_context_guard_exclusion": guard_exclusion,
        },
        "passed": passed,
    }


def build_audit(mini_dir: Path, agentless_dirs: list[Path]) -> dict[str, Any]:
    mini = audit_run(mini_dir)
    agentless = [audit_run(path) for path in agentless_dirs]
    agentless_pass = any(row["passed"] for row in agentless)
    overall = bool(mini["passed"] and agentless_pass)
    return {
        "schema_version": 1,
        "audit_id": "rq5-local-family-breadth-llama31-v1-agent-transport-smoke",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "model_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "scope": "post_confirmatory_family_breadth_transport_gate",
        "test_partition_accessed": False,
        "selection": {
            "mini": "first sorted TRAIN task with prepared Agentless structure and cached Docker image",
            "agentless_primary": "same outcome-blind TRAIN fixture as mini",
            "agentless_feasible_retry": "previously frozen outcome-blind minimum-context TRAIN fixture from rq5-api-agentless-smoke-v1.0",
        },
        "status": "PASS" if overall else "BLOCKED",
        "mini_swe_agent": mini,
        "agentless_attempts": agentless,
        "gate": {
            "mini_swe_agent_transport": "PASS" if mini["passed"] else "FAIL",
            "agentless_transport": "PASS" if agentless_pass else "FAIL_CONTEXT_GUARD",
            "schema_and_reconstructability": "PASS" if overall else "INCOMPLETE",
            "extension_authorized_to_scale": overall,
        },
        "scientific_disposition": (
            "scale frozen extension"
            if overall
            else "do not scale; preserve governed exclusions and report Agentless incompatibility under frozen context cap"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the Llama 3.1 agent transport gate")
    parser.add_argument("--mini-dir", type=Path, required=True)
    parser.add_argument("--agentless-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = build_audit(args.mini_dir, args.agentless_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "gate": payload["gate"]}, indent=2))


if __name__ == "__main__":
    main()
