"""Check a bounded-tranche cell before enabling offline outcome evaluation."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes
from scripts.rq5_siliconflow_agent_wiring import MANIFEST, STATE
from tracecalib.instrumentation.schema import RunRecord, RunStatus, TraceEvent

IDENTITY = {
    "run_id": "run_id",
    "task_id": "instance_id",
    "repository": "repository",
    "repository_commit": "base_commit",
    "agent_id": "agent",
    "model_id": "model_id",
    "condition": "condition",
}


def validate_candidate(
    cell: dict[str, Any],
    record: dict[str, Any],
    normalized_trace: list[TraceEvent],
    predictions: list[dict[str, Any]],
    successful_attempts: int,
    stopped_attempts: int,
) -> None:
    if any(record.get(key) != cell[value] for key, value in IDENTITY.items()):
        raise ValueError("Run record does not match the frozen cell")
    if (
        record.get("runner_scope") != "rq5_siliconflow"
        or record.get("provider") != f"siliconflow/{cell['family']}"
        or record.get("status") != RunStatus.COMPLETED_VALID_AGENT_FAILURE
        or record.get("resolved") is not None
        or record.get("infrastructure_reason")
        or record.get("private_secret_scan_pass") is not True
        or record.get("test_outcomes_read") is not False
    ):
        raise ValueError(
            "Only complete, unevaluated SiliconFlow trajectories may enter the harness"
        )
    if stopped_attempts or successful_attempts != record.get("api_call_count"):
        raise ValueError("Provider attempt accounting does not support evaluation")
    probes = [
        event.progress
        for event in normalized_trace
        if event.event_type == "uncertainty_probe" and "verbal_confidence" in event.uncertainty
    ]
    if (
        successful_attempts <= 4
        or not any(
            event.event_type != "uncertainty_probe" and event.model_response_ref
            for event in normalized_trace
        )
        or any(
            event.run_id != cell["run_id"]
            or event.task_id != cell["instance_id"]
            or event.model_id != cell["model_id"]
            or event.agent_id != cell["agent"]
            for event in normalized_trace
        )
        or sorted(probes) != [0.25, 0.5, 0.75, 1.0]
    ):
        raise ValueError("Normalized trace or confidence checkpoints are incomplete")
    if (
        len(predictions) != 1
        or predictions[0].get("instance_id") != cell["instance_id"]
        or predictions[0].get("model_name_or_path") != cell["model_id"]
        or not isinstance(predictions[0].get("model_patch"), str)
    ):
        raise ValueError("Expected exactly one patch prediction for the frozen cell")


def read_attempt_counts(ledger: Path, run_id: str) -> tuple[int, int]:
    # The evaluator only reads. An absent ledger must never become an empty ledger.
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        counts = dict(
            db.execute(
                "SELECT status, COUNT(*) FROM attempts WHERE run_id = ? GROUP BY status", (run_id,)
            ).fetchall()
        )
    success = counts.pop("transport_ok", 0)
    return success, sum(counts.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    raw, digest = checked_bytes(MANIFEST)
    matches = [row for row in json.loads(raw)["cells"] if row["run_id"] == args.run_id]
    if len(matches) != 1:
        raise SystemExit("Run ID is absent or duplicated in the frozen tranche")
    run_dir = STATE / "runs" / args.run_id
    record = json.loads((run_dir / "run_record.json").read_bytes())
    RunRecord.model_validate(record)
    trace = [
        TraceEvent.model_validate_json(line)
        for line in (run_dir / "normalized_trace.jsonl").read_bytes().splitlines()
        if line.strip()
    ]
    predictions = json.loads((run_dir / "prediction.json").read_bytes())
    validate_candidate(
        matches[0],
        record,
        trace,
        predictions,
        *read_attempt_counts(STATE / "budget.sqlite", args.run_id),
    )
    print(json.dumps({"status": "HARNESS_READY", "run_id": args.run_id, "tranche_sha256": digest}))


if __name__ == "__main__":
    main()
