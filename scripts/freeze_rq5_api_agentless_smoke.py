from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/frozen/rq5_api_agentless_smoke_protocol.json"
REPORT = ROOT / "reports/RQ5_API_AGENTLESS_SMOKE_FREEZE.md"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    execution_path = ROOT / "artifacts/frozen/rq5_api_execution_protocol.json"
    manifest_path = ROOT / "artifacts/study_task_manifest.json"
    screen_path = ROOT / "artifacts/protocol_amendments/agentless_context_feasibility_screen.json"
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    partitions = {row["instance_id"]: row["partition"] for row in manifest["tasks"]}
    candidates = [
        row
        for row in screen["technical_screen"]
        if row["condition"] == "clean"
        and row["feasible"] is True
        and partitions.get(row["instance_id"]) in {"train", "calibration"}
    ]
    candidates.sort(
        key=lambda row: (row["lengths"]["min_joint_primary_context_tokens"], row["instance_id"])
    )
    if not candidates:
        raise SystemExit("No outcome-blind non-TEST feasible Agentless smoke candidate")
    selected = candidates[0]
    if selected["instance_id"] != "django__django-15499":
        raise SystemExit("Prospective Agentless smoke selection changed")
    inputs = [
        execution_path,
        manifest_path,
        screen_path,
        ROOT / "scripts/run_rq5_api_agentless_single.py",
        ROOT / "scripts/run_agentless_single.py",
        ROOT / "configs/agents.yaml",
        ROOT / "configs/api_pricing_snapshot.yaml",
        ROOT / f"data/cache/agentless_structures/{selected['instance_id']}.json",
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "FROZEN",
        "protocol_id": "rq5-api-agentless-smoke-v1.0",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "provider_accessed_at_utc": execution["provider_accessed_at_utc"],
        "gateway_base_url": execution["gateway"]["base_url"],
        "models": execution["models"],
        "scope": {
            "partition": partitions[selected["instance_id"]],
            "instance_id": selected["instance_id"],
            "condition": "clean",
            "agent": "agentless",
            "max_repair_samples": 1,
            "test_partition_accessed": False,
        },
        "selection": {
            "outcome_blind": True,
            "rule": (
                "Among clean, technically feasible, structure-ready TRAIN/CAL candidates, "
                "minimize frozen min_joint_primary_context_tokens then instance_id."
            ),
            "candidate_count": len(candidates),
            "selected_context_tokens": selected["lengths"]["min_joint_primary_context_tokens"],
            "outcome_fields_used": [],
        },
        "request_contract": {
            "temperature": 0.0,
            "max_tokens": 1024,
            "stream": False,
            "provider_specific_parameters": False,
            "retry_policy": execution["retry_policy"],
            "deepseek_probe_compatibility_max_tokens": 4096,
        },
        "context_guard": {
            "cap_tokens": 12000,
            "amendment": "04",
            "selected_feasible": True,
        },
        "acceptance": [
            "all_four_exact_model_ids_returned",
            "at_least_one_primary_response_per_family",
            "four_confidence_checkpoints_per_family",
            "schema_valid_reconstructable_trace_per_family",
            "common_black_box_feature_contract_complete",
            "complete_cost_ledger",
            "private_secret_scan_pass",
        ],
        "safety_guard_cny": 500.0,
        "cost_policy": "cost_is_measured_not_an_optimization_or_scientific_stopping_rule",
        "main_manifest_mutation": "FORBIDDEN",
        "input_sha256": {str(path.relative_to(ROOT)): _sha(path) for path in inputs},
    }
    payload["manifest_sha256"] = _canonical(payload)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    selected_id = selected["instance_id"]
    selected_partition = partitions[selected_id]
    selected_tokens = selected["lengths"]["min_joint_primary_context_tokens"]
    report = f"""# RQ5 Agentless API Compatibility Smoke Freeze

Status: **FROZEN**

- Protocol: `{payload['protocol_id']}`
- Scope: one clean **non-TEST** Agentless task, `{selected_id}` ({selected_partition}).
- Selection: outcome-blind technical feasibility; minimum frozen joint context envelope
  ({selected_tokens} tokens), then instance ID.
- Models: `{', '.join(payload['models'].values())}`.
- TEST accessed: **no**.
- Frozen 912-cell RQ5 main manifest modified: **no**.
- Cost: measured as an outcome; the CNY 500 guard is runaway protection only.
- Manifest SHA-256: `{payload['manifest_sha256']}`.
"""
    REPORT.write_text(report, encoding="utf-8")
    REPORT.with_suffix(REPORT.suffix + ".sha256").write_text(
        f"{_sha(REPORT)}  {REPORT.name}\n", encoding="utf-8"
    )
    print(json.dumps({"status": "FROZEN", "task": selected["instance_id"]}, indent=2))


if __name__ == "__main__":
    main()
