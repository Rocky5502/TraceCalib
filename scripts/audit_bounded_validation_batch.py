from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from run_full_study import _cell, bounded_validation_batch

from tracecalib.instrumentation.schema import TraceEvent


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def audit_run(run_dir: Path, model_key: str, agent_id: str) -> dict[str, Any]:
    record = _load(run_dir / "run_record.json")
    summary = _load(run_dir / "evaluation" / "summary.json")
    events = [
        TraceEvent.model_validate(json.loads(line))
        for line in (run_dir / "normalized_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    response_events = [
        event
        for event in events
        if event.model_response_ref and not event.metadata.get("measurement_only")
    ]
    probe_events = [event for event in events if event.event_type == "uncertainty_probe"]
    attachment = record.get("uncertainty_attachment") or {}
    coverage = record.get("uncertainty_coverage") or {}
    usage = record.get("uncertainty_instrumentation_usage") or {}
    checks = {
        "valid_run_status": record.get("status")
        in {"completed_valid_success", "completed_valid_agent_failure"},
        "harness_accounted": summary.get("completed") is True
        or summary.get("empty_patch") is True,
        "harness_error_free": summary.get("harness_error") is False,
        "response_events_reconstructable": len(response_events) + len(probe_events)
        == int(attachment.get("response_events", -1)),
        "response_measurements_complete": int(attachment.get("missing_response_events", -1))
        == 0,
        "token_metrics_complete": int(coverage.get("missing_token_metric_events", -1)) == 0,
        "four_checkpoint_probes": len(probe_events) == 4
        and int(record.get("confidence_probe_count", 0)) == 4,
        "checkpoint_measurements_complete": int(
            coverage.get("incomplete_checkpoint_probe_events", -1)
        )
        == 0,
        "instrumentation_accounted": int(usage.get("requests", 0)) > 0,
    }
    return {
        "run_id": record["run_id"],
        "instance_id": record["task_id"],
        "model_key": model_key,
        "agent_id": agent_id,
        "status": record["status"],
        "resolved": summary.get("resolved"),
        "trace_event_count": len(events),
        "genuine_response_events": len(response_events),
        "checkpoint_probe_events": len(probe_events),
        "primary_input_tokens": int(usage.get("primary_input_tokens", 0)),
        "primary_output_tokens": int(usage.get("primary_output_tokens", 0)),
        "instrumentation_input_tokens": int(usage.get("instrumentation_input_tokens", 0)),
        "instrumentation_output_tokens": int(usage.get("instrumentation_output_tokens", 0)),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the six-cell bounded frozen batch")
    parser.add_argument("--plan", type=Path, default=Path("artifacts/full_study_plan.json"))
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/bounded_validation_batch_audit.json")
    )
    args = parser.parse_args()

    plan = _load(args.plan)
    selected = bounded_validation_batch([_cell(row) for row in plan.get("cells") or []])
    cells = [audit_run(args.runs / cell.run_id, cell.model_key, cell.agent_id) for cell in selected]
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS" if len(cells) == 6 and all(cell["passed"] for cell in cells) else "FAIL",
        "selected_cells": len(cells),
        "passing_cells": sum(cell["passed"] for cell in cells),
        "model_agent_pairs": sorted(
            f"{cell['model_key']}::{cell['agent_id']}" for cell in cells
        ),
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    compact = {
        key: payload[key] for key in ("status", "selected_cells", "passing_cells")
    }
    print(json.dumps(compact, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
