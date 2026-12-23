"""Reconcile a terminal Agentless provider failure without another provider call."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def reconcile(run_id: str, tranche: Path, run_root: Path, ledger: Path) -> dict[str, Any]:
    manifest = _load(tranche)
    matches = [cell for cell in manifest.get("cells", []) if cell.get("run_id") == run_id]
    if len(matches) != 1 or matches[0].get("agent") != "agentless":
        raise ValueError("run is not one exact frozen Agentless tranche cell")
    cell = matches[0]
    run_dir = run_root / run_id
    outer_record = run_dir / "run_record.json"
    if outer_record.exists():
        raise ValueError("outer run record already exists")
    core_records = list((run_dir / "core").glob("*/run_record.json"))
    if len(core_records) != 1:
        raise ValueError("expected exactly one preserved core run record")
    core_path = core_records[0]
    core = _load(core_path)
    with ledger.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("run_id") == run_id]
    if not rows or any(row.get("status") == "VALID" for row in rows):
        raise ValueError("reconciliation requires provider failures and no valid response")
    if not all(row.get("status") == "INFRASTRUCTURE_FAILURE" for row in rows):
        raise ValueError("unexpected ledger disposition")
    statuses = sorted({str(row.get("http_status") or "NOT_EXPOSED") for row in rows})

    prediction_source = core_path.parent / "prediction.json"
    prediction = json.loads(prediction_source.read_text(encoding="utf-8"))
    prediction[0]["model_name_or_path"] = cell["model_id"]
    prediction_path = run_dir / "prediction.json"
    prediction_path.write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")
    trace_path = run_dir / "normalized_trace.jsonl"
    trace_path.write_text("", encoding="utf-8")
    spend = sum(float(row.get("estimated_charge_cny") or 0) for row in rows)
    record = core | {
        "run_id": run_id,
        "protocol_id": manifest["protocol_id"],
        "task_id": cell["instance_id"],
        "agent_id": "agentless",
        "model_id": cell["model_id"],
        "provider": f"zhizengzeng_gateway/{cell['family']}",
        "deployment": "remote_black_box_api",
        "quantization": None,
        "condition": cell["condition"],
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "status": "provider_failure",
        "resolved": None,
        "infrastructure_reason": (
            "nonretryable_provider_http_statuses=" + ",".join(statuses)
            + "; outer_wrapper_reconciled_without_provider_call"
        ),
        "trace_path": str(trace_path),
        "prediction_path": str(prediction_path),
        "normalized_event_count": 0,
        "api_call_count": len(rows),
        "valid_primary_response_count": 0,
        "confidence_probe_count": 0,
        "estimated_cost_cny": round(spend, 6),
        "test_outcomes_read": False,
        "runner_scope": "rq5_api_main",
        "reconciliation": {
            "inference_calls_added": 0,
            "reason": "outer wrapper failed while reading an intentionally absent trace",
            "core_record_sha256": hashlib.sha256(core_path.read_bytes()).hexdigest(),
        },
    }
    outer_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {
        "status": record["status"],
        "run_id": run_id,
        "http_statuses": statuses,
        "inference_calls_added": 0,
        "estimated_cost_cny": record["estimated_cost_cny"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tranche", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.run_id, args.tranche, args.run_root, args.ledger)))


if __name__ == "__main__":
    main()
