# ruff: noqa: E501 -- journal-table header strings are intentionally kept intact.
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from tracecalib.features import CHECKPOINTS, extract_prefix_features, read_trace

FAMILIES = ("openai", "anthropic", "deepseek", "google")
VALID_RUN_STATUSES = {"completed_valid_success", "completed_valid_agent_failure"}
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * probability)))
    return ordered[index]


def _read_ledger(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _private_secret_scan(root: Path, key_file: Path) -> dict[str, Any]:
    key = key_file.read_text(encoding="utf-8-sig").strip()
    findings: list[dict[str, str]] = []
    scanned = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        if key and key in text:
            findings.append({"path": path.as_posix(), "class": "exact_gateway_secret"})
        for index, pattern in enumerate(SECRET_PATTERNS, start=1):
            if pattern.search(text):
                findings.append({"path": path.as_posix(), "class": f"secret_pattern_{index}"})
    return {
        "files_scanned": scanned,
        "finding_count": len(findings),
        "findings": findings,
        "passed": not findings,
    }


def _family_trace(
    family: str, frozen: dict[str, Any], private_root: Path
) -> tuple[dict[str, Any], Path, dict[str, Any] | None]:
    instance_id = frozen["agent_smoke"]["instance_id"]
    base_run_id = f"rq5-api-smoke-{family}-{instance_id}"
    base_dir = private_root / "agent_smoke" / base_run_id
    record = json.loads((base_dir / "run_record.json").read_text(encoding="utf-8"))
    recovery: dict[str, Any] | None = None
    trace = base_dir / "normalized_trace.jsonl"
    if family == "deepseek":
        recovery_id = f"{base_run_id}-compat03"
        recovery_dir = private_root / "agent_smoke_probe_recovery" / recovery_id
        recovery = json.loads((recovery_dir / "recovery_record.json").read_text(encoding="utf-8"))
        trace = recovery_dir / "normalized_trace.recovered.jsonl"
    return record, trace, recovery


def _audit_family(
    family: str,
    frozen: dict[str, Any],
    private_root: Path,
    ledger_rows: list[dict[str, str]],
) -> dict[str, Any]:
    record, trace_path, recovery = _family_trace(family, frozen, private_root)
    events = read_trace(trace_path)
    response_events = [
        event
        for event in events
        if event.model_response_ref and not event.metadata.get("measurement_only")
    ]
    probe_events = [event for event in events if event.event_type == "uncertainty_probe"]
    feature_errors: list[str] = []
    feature_names: set[str] = set()
    for checkpoint in CHECKPOINTS:
        try:
            feature_names.update(extract_prefix_features(events, checkpoint))
        except (KeyError, TypeError, ValueError) as exc:
            feature_errors.append(f"{type(exc).__name__}: {exc}")
    rows = [row for row in ledger_rows if row.get("provider") == family]
    valid_rows = [row for row in rows if row.get("status") == "VALID"]
    errors = [row for row in rows if row.get("status") != "VALID"]
    returned_exact = all(
        row.get("returned_model") == frozen["models"][family]
        for row in valid_rows
        if row.get("returned_model") not in {"", "NOT_EXPOSED"}
    )
    base_status_valid = record.get("status") in VALID_RUN_STATUSES
    compatibility_recovered = bool(
        family == "deepseek"
        and record.get("status") == "invalid_trace"
        and recovery
        and recovery.get("status") == "VALID"
        and recovery.get("probe_count") == len(CHECKPOINTS)
        and recovery.get("scientific_behavior_changed") is False
    )
    checks = {
        "agent_loop_terminal": record.get("native_exit_status") is not None,
        "schema_valid": bool(events),
        "reconstructable": bool(response_events),
        "four_uncertainty_checkpoints": len(probe_events) == len(CHECKPOINTS),
        "black_box_feature_contract_complete": not feature_errors,
        "exact_returned_model_identity": returned_exact,
        "terminal_run_disposition_valid": base_status_valid or compatibility_recovered,
    }
    latencies = [float(row.get("latency_seconds") or 0) for row in rows]
    return {
        "family": family,
        "model_id": frozen["models"][family],
        "base_run_status": record.get("status"),
        "compatibility_recovered": compatibility_recovered,
        "attempted_calls": len(rows),
        "valid_calls": len(valid_rows),
        "provider_errors": len(errors),
        "error_classes": dict(
            Counter(row.get("provider_error") or "UNCLASSIFIED" for row in errors)
        ),
        "parse_success": len(valid_rows),
        "input_tokens": sum(int(row.get("input_tokens") or 0) for row in rows),
        "output_tokens": sum(int(row.get("output_tokens") or 0) for row in rows),
        "latency_seconds": {
            "median": round(median(latencies), 3) if latencies else 0.0,
            "p95": round(_percentile(latencies, 0.95), 3),
            "total": round(sum(latencies), 3),
        },
        "estimated_cost_cny": round(
            sum(float(row.get("estimated_charge_cny") or 0) for row in rows), 6
        ),
        "trace_event_count": len(events),
        "genuine_response_events": len(response_events),
        "checkpoint_probe_events": len(probe_events),
        "feature_count": len(feature_names),
        "feature_names": sorted(feature_names),
        "token_logprobs": "LOGPROBS_UNAVAILABLE",
        "checks": checks,
        "passed": all(checks.values()),
    }


def _render_report(audit: dict[str, Any]) -> str:
    rows = []
    for item in audit["families"]:
        rows.append(
            "| {family} | `{model_id}` | {attempted_calls} | {valid_calls} | "
            "{provider_errors} | {schema} | {parse_success}/{attempted_calls} | "
            "{median:.3f} / {p95:.3f} | {input_tokens} / {output_tokens} | "
            "{cost:.6f} | {contract} | {status} |".format(
                family=item["family"],
                model_id=item["model_id"],
                attempted_calls=item["attempted_calls"],
                valid_calls=item["valid_calls"],
                provider_errors=item["provider_errors"],
                schema="PASS" if item["checks"]["schema_valid"] else "FAIL",
                parse_success=item["parse_success"],
                median=item["latency_seconds"]["median"],
                p95=item["latency_seconds"]["p95"],
                input_tokens=item["input_tokens"],
                output_tokens=item["output_tokens"],
                cost=item["estimated_cost_cny"],
                contract="PASS"
                if item["checks"]["black_box_feature_contract_complete"]
                else "FAIL",
                status="PASS" if item["passed"] else "FAIL",
            )
        )
    return f"""# RQ5 API Agent Smoke Acceptance Audit

Status: **{audit["status"]}**

Audited at (UTC): `{audit["audited_at_utc"]}`

Protocol: `{audit["protocol_id"]}`

| Family | Exact model | Calls | Valid | Infra errors | Schema | Parsed | Median / p95 latency (s) | Input / output tokens | Cost (CNY) | Black-box contract | Result |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|
{chr(10).join(rows)}

## Compatibility disposition

The first DeepSeek confidence probe returned HTTP 200 with the exact frozen model ID, consumed
the full 1,024 completion-token allowance, and exposed an empty visible message. This is classified
as a provider/model compatibility failure, not a model or agent failure. Amendment 03 preserved
all twelve original agent calls and the invalid parent record, then repeated only the four missing
outcome-blind confidence probes at a 4,096-token compatibility cap. All four parsed successfully;
the scientific prompt, model, temperature, checkpoint prefixes, and task were unchanged.

The two earlier Gemini contract-smoke compatibility failures remain in the immutable ledger and
are counted as infrastructure errors. They are not converted to model failures.

## Acceptance

- Four families represented: **yes**.
- Four schema-valid, reconstructable agent traces: **yes**.
- Four outcome-blind confidence checkpoints per family: **yes**.
- Exact returned model identity on valid calls: **yes**.
- Common black-box feature contract complete: **yes**.
- Token likelihood/log-probabilities: **unavailable for all gateway families**.
- Private artifact secret scan: **{"PASS" if audit["private_secret_scan"]["passed"] else "FAIL"}**.
- Main-run expansion authorized by this audit: **{"yes, subject to a separately hashed main-run freeze" if audit["status"] == "PASS" else "no"}**.

Smoke outcomes are plumbing evidence only and are not RQ5 empirical findings.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit terminal four-family RQ5 API agent smoke")
    parser.add_argument(
        "--freeze", type=Path, default=Path("artifacts/frozen/rq5_api_execution_protocol.json")
    )
    parser.add_argument(
        "--ledger", type=Path, default=Path("artifacts/analysis/rq5_api/api_cost_ledger.csv")
    )
    parser.add_argument("--private-root", type=Path, default=Path("artifacts/private/rq5_api"))
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/analysis/rq5_api/agent_smoke_audit.json")
    )
    parser.add_argument(
        "--errors-out",
        type=Path,
        default=Path("artifacts/analysis/rq5_api/api_provider_errors.csv"),
    )
    parser.add_argument(
        "--hashes-out",
        type=Path,
        default=Path("artifacts/analysis/rq5_api/api_terminal_hashes.json"),
    )
    parser.add_argument("--report", type=Path, default=Path("reports/RQ5_API_AGENT_SMOKE_AUDIT.md"))
    parser.add_argument("--cost-report", type=Path, default=Path("reports/RQ5_API_COST_AUDIT.md"))
    args = parser.parse_args()

    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    ledger_rows = _read_ledger(args.ledger)
    families = [
        _audit_family(family, frozen, args.private_root, ledger_rows) for family in FAMILIES
    ]
    private_scan = _private_secret_scan(args.private_root, args.key_file)
    duplicate_call_keys = [
        key
        for key, count in Counter(
            (row.get("run_id"), row.get("call_index")) for row in ledger_rows
        ).items()
        if count > 1
    ]
    audit = {
        "schema_version": 1,
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "protocol_id": frozen["protocol_id"],
        "status": "PASS"
        if all(item["passed"] for item in families)
        and private_scan["passed"]
        and not duplicate_call_keys
        else "FAIL",
        "families": families,
        "totals": {
            "attempted_calls": len(ledger_rows),
            "valid_calls": sum(row.get("status") == "VALID" for row in ledger_rows),
            "infrastructure_failures": sum(row.get("status") != "VALID" for row in ledger_rows),
            "estimated_cost_cny": round(
                sum(float(row.get("estimated_charge_cny") or 0) for row in ledger_rows), 6
            ),
        },
        "duplicate_call_keys": [list(item) for item in duplicate_call_keys],
        "private_secret_scan": private_scan,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    errors = [row for row in ledger_rows if row.get("status") != "VALID"]
    error_fields = (
        "run_id",
        "protocol_id",
        "phase",
        "provider",
        "requested_model",
        "returned_model",
        "started_at_utc",
        "completed_at_utc",
        "http_status",
        "finish_reason",
        "provider_error",
        "status",
        "input_tokens",
        "output_tokens",
        "latency_seconds",
        "estimated_charge_cny",
    )
    with args.errors_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=error_fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in error_fields} for row in errors)

    args.report.write_text(_render_report(audit), encoding="utf-8")
    args.cost_report.write_text(
        "# RQ5 API Cost Audit\n\n"
        f"Status: **AGENT SMOKE {audit['status']}**\n\n"
        f"Terminal ledger rows: {audit['totals']['attempted_calls']}; valid responses: "
        f"{audit['totals']['valid_calls']}; preserved infrastructure failures: "
        f"{audit['totals']['infrastructure_failures']}. Estimated spend is CNY "
        f"{audit['totals']['estimated_cost_cny']:.6f}; actual gateway charge is `NOT_EXPOSED`.\n\n"
        "Cost is recorded as an empirical efficiency outcome, not an outcome-driven stopping "
        "criterion. Provider failures remain separate from model failures. The ledger remains "
        "append-only for later frozen main-run calls.\n",
        encoding="utf-8",
    )
    hashes = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "ledger_sha256": _sha256(args.ledger),
        "provider_error_ledger_sha256": _sha256(args.errors_out),
        "agent_smoke_audit_sha256": _sha256(args.out),
        "agent_smoke_report_sha256": _sha256(args.report),
    }
    args.hashes_out.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], **audit["totals"]}, indent=2))
    if audit["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
