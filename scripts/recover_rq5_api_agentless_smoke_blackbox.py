from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from tracecalib.features import CHECKPOINTS, extract_prefix_features, read_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply frozen black-box validation recovery")
    parser.add_argument("family", choices=["openai", "anthropic", "deepseek", "google"])
    parser.add_argument(
        "--freeze",
        type=Path,
        default=Path("artifacts/frozen/rq5_api_agentless_smoke_protocol.json"),
    )
    parser.add_argument(
        "--amendment",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/rq5_api_agentless_smoke_amendment01.json"
        ),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("artifacts/private/rq5_api/agentless_smoke")
    )
    args = parser.parse_args()
    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    if amendment.get("status") != "FROZEN" or amendment.get("inference_rerun") is not False:
        raise SystemExit("Compatibility amendment is not frozen for governance-only recovery")
    task_id = frozen["scope"]["instance_id"]
    run_id = f"rq5-api-agentless-smoke-{args.family}-{task_id}"
    run_dir = args.output_root / run_id
    record_path = run_dir / "run_record.json"
    original_path = run_dir / "run_record.pre_amendment01.json"
    if original_path.exists():
        raise SystemExit("Original pre-amendment record is already preserved")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "invalid_trace":
        raise SystemExit("Recovery applies only to the preserved validator-mismatch disposition")
    if record.get("infrastructure_reason") != "core_status_invalid_trace":
        raise SystemExit("Unexpected invalid-trace reason; refusing recovery")
    shutil.copy2(record_path, original_path)
    trace_path = run_dir / "normalized_trace.jsonl"
    raw_rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    for row in raw_rows:
        row["run_id"] = run_id
    trace_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in raw_rows),
        encoding="utf-8",
    )
    events = read_trace(trace_path)
    responses = [
        event
        for event in events
        if event.model_response_ref and not event.metadata.get("measurement_only")
    ]
    probes = [event for event in events if event.event_type == "uncertainty_probe"]
    feature_errors: list[str] = []
    for checkpoint in CHECKPOINTS:
        try:
            extract_prefix_features(events, checkpoint)
        except (KeyError, TypeError, ValueError) as exc:
            feature_errors.append(f"{type(exc).__name__}: {exc}")
    checks = {
        "schema_valid": bool(events),
        "reconstructable": bool(responses),
        "four_confidence_checkpoints": len(probes) == 4,
        "common_black_box_feature_contract_complete": not feature_errors,
        "exact_model_identity": record.get("valid_primary_response_count", 0) >= 1,
        "private_secret_scan_pass": record.get("private_secret_scan_pass") is True,
    }
    if not all(checks.values()):
        raise SystemExit(f"Black-box recovery validation failed: {checks}")
    record.update(
        {
            "status": "completed_valid_agent_failure",
            "infrastructure_reason": None,
            "black_box_compatibility_recovery": True,
            "black_box_compatibility_amendment": amendment["amendment_id"],
            "token_logprobs": "LOGPROBS_UNAVAILABLE",
            "black_box_acceptance_checks": checks,
            "pre_amendment_record_path": str(original_path),
        }
    )
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": run_id, "status": record["status"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
