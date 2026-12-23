"""Reconcile the excluded native baseline from existing private evidence, without inference."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_rq3_v2_native_baseline import (
    AUDIT,
    MODEL,
    MODEL_KEY,
    ROOT,
    digest,
    now,
    write_json,
)
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.features.prefix import read_trace
from tracecalib.instrumentation.uncertainty import attach_response_uncertainty

RECEIPT = Path("artifacts/audits/rq3_v2_native_format_receipt_audit.json")


def audit() -> dict:
    attempt = json.loads(AUDIT.read_bytes())
    log = ROOT / "server" / f"{MODEL_KEY}.requests.jsonl"
    native = ROOT / "native_trajectory.json"
    trace = ROOT / "measured_trace.jsonl"
    for path, expected in (
        (log, attempt["server_log_sha256"]),
        (native, attempt["native"]["native_trajectory_sha256"]),
        (trace, attempt["private_trace_sha256"]),
    ):
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Original excluded evidence changed: {path.name}")
    recorded = read_trace(trace)
    identity = recorded[0]
    requests = attempt["baseline_usage"]["requests"]
    messages = json.loads(native.read_bytes())["messages"]
    recovered = recover_format_rejections(messages)
    normalized = MiniSweAgentAdapter(AdapterContext(
        run_id=identity.run_id, task_id=identity.task_id, repository=identity.repository,
        agent_id=identity.agent_id, model_id=MODEL, provider=identity.provider, seed=identity.seed,
    )).normalize_messages(recovered)
    verify_native_receipts(normalized, log, requests)
    _, attachment = attach_response_uncertainty(normalized, log)
    if attachment["missing_response_events"] or len(recovered) <= len(messages):
        raise ValueError("Expected complete measurements after restoring rejected responses")
    return {
        "status": "NATIVE_RESPONSES_RECONCILED_CHECKPOINT_REMEASUREMENT_REQUIRED",
        "created_at_utc": now(),
        "original_audit_sha256": digest(AUDIT.read_bytes()),
        "server_baseline_requests": requests,
        "original_native_responses": sum(e.event_type == "assistant" for e in recorded),
        "recovered_native_responses": attachment["response_events"],
        "recovered_format_rejections": len(recovered) - len(messages),
        "missing_response_metrics_after_recovery": attachment["missing_response_events"],
        "checkpoint_probe_reuse_allowed": False,
        "study_cells": 0,
        "model_calls": 0,
    }


if __name__ == "__main__":
    receipt = audit()
    write_json(RECEIPT, receipt)
    print(receipt["status"])
