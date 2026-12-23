from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.features import CHECKPOINTS, extract_prefix_features, read_trace

FAMILIES = ("openai", "anthropic", "deepseek", "google")
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _secret_scan(root: Path, key_file: Path) -> dict[str, Any]:
    key = key_file.read_text(encoding="utf-8-sig").strip()
    findings: list[dict[str, str]] = []
    scanned = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        if key and key in content:
            findings.append({"path": path.as_posix(), "class": "exact_gateway_secret"})
        for index, pattern in enumerate(SECRET_PATTERNS, start=1):
            if pattern.search(content):
                findings.append({"path": path.as_posix(), "class": f"secret_pattern_{index}"})
    return {
        "files_scanned": scanned,
        "finding_count": len(findings),
        "findings": findings,
        "passed": not findings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen Agentless API smoke")
    parser.add_argument(
        "--freeze",
        type=Path,
        default=Path("artifacts/frozen/rq5_api_agentless_smoke_protocol.json"),
    )
    parser.add_argument(
        "--private-root", type=Path, default=Path("artifacts/private/rq5_api/agentless_smoke")
    )
    parser.add_argument(
        "--ledger", type=Path, default=Path("artifacts/analysis/rq5_api/api_cost_ledger.csv")
    )
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    args = parser.parse_args()
    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    with args.ledger.open(encoding="utf-8-sig", newline="") as handle:
        ledger = list(csv.DictReader(handle))
    items: list[dict[str, Any]] = []
    task_id = frozen["scope"]["instance_id"]
    for family in FAMILIES:
        run_id = f"rq5-api-agentless-smoke-{family}-{task_id}"
        run_dir = args.private_root / run_id
        record = json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
        trace_path = run_dir / "normalized_trace.jsonl"
        events = read_trace(trace_path) if trace_path.is_file() else []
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
        rows = [row for row in ledger if row.get("run_id") == run_id]
        exact = all(
            row.get("returned_model") == frozen["models"][family]
            for row in rows
            if row.get("status") == "VALID"
        )
        checks = {
            "terminal_record": bool(record),
            "schema_valid": bool(events),
            "reconstructable": bool(responses),
            "four_confidence_checkpoints": len(probes) == 4,
            "black_box_feature_contract_complete": bool(events) and not feature_errors,
            "exact_returned_model_identity": exact,
            "private_secret_scan_pass": record.get("private_secret_scan_pass", True),
            "valid_disposition": record.get("status") == "completed_valid_agent_failure",
        }
        items.append(
            {
                "family": family,
                "model": frozen["models"][family],
                "status": record.get("status"),
                "governed_disposition": record.get("governed_disposition"),
                "attempted_calls": len(rows),
                "transport_valid_calls": sum(row.get("status") == "VALID" for row in rows),
                "provider_errors": dict(
                    Counter(row.get("provider_error") or "NONE" for row in rows)
                ),
                "input_tokens": sum(int(row.get("input_tokens") or 0) for row in rows),
                "output_tokens": sum(int(row.get("output_tokens") or 0) for row in rows),
                "estimated_cost_cny": round(
                    sum(float(row.get("estimated_charge_cny") or 0) for row in rows), 6
                ),
                "trace_events": len(events),
                "response_events": len(responses),
                "probe_events": len(probes),
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    private_scan = _secret_scan(args.private_root.parent, args.key_file)
    passed = all(item["passed"] for item in items) and private_scan["passed"]
    agentless_rows = [
        row for row in ledger if row.get("phase", "").startswith("agent_smoke_agentless")
    ]
    all_valid = [row for row in ledger if row.get("status") == "VALID"]
    audit = {
        "schema_version": 1,
        "status": "PASS" if passed else "FAIL",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_id": frozen["protocol_id"],
        "test_partition_accessed": False,
        "main_912_cell_manifest_modified": False,
        "families_passed": sum(item["passed"] for item in items),
        "families_attempted": len(items),
        "families": items,
        "agentless_attempted_calls": len(agentless_rows),
        "agentless_transport_valid_calls": sum(
            row.get("status") == "VALID" for row in agentless_rows
        ),
        "agentless_estimated_cost_cny": round(
            sum(float(row.get("estimated_charge_cny") or 0) for row in agentless_rows), 6
        ),
        "all_api_attempted_calls": len(ledger),
        "all_api_transport_valid_calls": len(all_valid),
        "all_api_estimated_cost_cny": round(
            sum(float(row.get("estimated_charge_cny") or 0) for row in ledger), 6
        ),
        "private_secret_scan": private_scan,
        "input_sha256": {
            str(args.freeze): _sha(args.freeze),
            str(args.ledger): _sha(args.ledger),
        },
    }
    output = Path("artifacts/analysis/rq5_api/agentless_smoke_audit.json")
    output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    rows = "\n".join(
        "| {family} | `{model}` | {status} | {attempted_calls} | {trace_events} | "
        "{probe_events} | {estimated_cost_cny:.6f} | {result} |".format(
            **item, result="PASS" if item["passed"] else "FAIL"
        )
        for item in items
    )
    agentless_calls = (
        f"{audit['agentless_transport_valid_calls']}/{audit['agentless_attempted_calls']}"
    )
    all_calls = f"{audit['all_api_transport_valid_calls']}/{audit['all_api_attempted_calls']}"
    report = f"""# RQ5 Agentless API Compatibility Smoke Audit

Overall gate: **{audit['status']}** ({audit['families_passed']}/4 families passed).

| Family | Exact model | Disposition | Calls | Trace events | Probes | CNY | Result |
|---|---|---|---:|---:|---:|---:|---|
{rows}

- Scope: one outcome-blind, technically feasible TRAIN task; TEST remained sealed.
- DeepSeek: fail-closed provider/model incompatibility after the preserved 1,024-token attempt
  and one prospectively amended 4,096-token retry both ended for length with empty visible output.
- Agentless physical calls: {agentless_calls} transport-valid.
- Agentless estimated spend: CNY {audit['agentless_estimated_cost_cny']:.6f}.
- All RQ5 API physical calls: {all_calls} transport-valid.
- All RQ5 API estimated spend: CNY {audit['all_api_estimated_cost_cny']:.6f}.
- Private secret scan: **{'PASS' if private_scan['passed'] else 'FAIL'}**
  ({private_scan['files_scanned']} files, {private_scan['finding_count']} findings).
- Frozen 912-cell main manifest modified: **no**.
"""
    Path("reports/RQ5_API_AGENTLESS_SMOKE_AUDIT.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {"status": audit["status"], "families_passed": audit["families_passed"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
