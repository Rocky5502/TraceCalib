from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    run_id = "rq5-api-agentless-smoke-deepseek-django__django-15499"
    root = Path("artifacts/private/rq5_api/agentless_smoke") / run_id
    core_records = list((root / "core").rglob("run_record.json"))
    if len(core_records) != 1:
        raise SystemExit("Expected exactly one preserved DeepSeek core record")
    core = json.loads(core_records[0].read_text(encoding="utf-8"))
    if core.get("normalized_event_count") != 0 or core.get("status") != "invalid_trace":
        raise SystemExit("DeepSeek failure evidence does not match the frozen trigger")
    ledger_path = Path("artifacts/analysis/rq5_api/api_cost_ledger.csv")
    with ledger_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("run_id") == run_id]
    envelopes = sorted(int(row.get("output_tokens") or 0) for row in rows)
    if envelopes != [1024, 4096]:
        raise SystemExit(f"Unexpected DeepSeek attempt evidence: {envelopes}")
    if any(
        row.get("status") != "VALID"
        or row.get("returned_model") != "deepseek-v4-flash"
        or row.get("finish_reason") != "length"
        for row in rows
    ):
        raise SystemExit("DeepSeek transport/model-identity evidence is inconsistent")
    spend = sum(float(row.get("estimated_charge_cny") or 0) for row in rows)
    payload = core | {
        "run_id": run_id,
        "protocol_id": "rq5-api-agentless-smoke-v1.0",
        "model_id": "deepseek-v4-flash",
        "provider": "zhizengzeng_gateway/deepseek",
        "deployment": "remote_black_box_api",
        "quantization": None,
        "status": "infrastructure_failure_rerunnable",
        "infrastructure_reason": (
            "PROVIDER_MODEL_INCOMPATIBLE: exact-model HTTP-200 responses exhausted both "
            "1024- and 4096-token envelopes in hidden reasoning, with empty visible "
            "localization content"
        ),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "governed_disposition": "FAIL_CLOSED_PROVIDER_MODEL_INCOMPATIBLE",
        "automatic_retry_allowed": False,
        "counts_as_agent_failure": False,
        "api_call_count": len(rows),
        "valid_transport_call_count": len(rows),
        "estimated_cost_cny": round(spend, 6),
        "compatibility_amendments_attempted": [
            "RQ5-API-AGENTLESS-SMOKE-AMENDMENT-02"
        ],
        "failed_attempt_evidence_preserved": True,
        "test_partition_accessed": False,
    }
    (root / "run_record.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"run_id": run_id, "status": payload["status"]}, indent=2))


if __name__ == "__main__":
    main()
