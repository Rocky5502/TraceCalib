"""Run the frozen CloudRouter chat contract against a synthetic fixture only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from scripts.audit_rq5_api_endpoint_readiness import cloudrouter_catalog_url
from scripts.run_rq5_deepseek_canonical_compatibility_smoke import parse_contract
from scripts.run_rq5_siliconflow_compatibility_smoke import load_env

PLAN = Path("artifacts/frozen/rq5_cloudrouter_synthetic_chat_contract_v1.json")
PLAN_SHA256 = "c7e9971b444ae2640a7f4c45ac7a189985a68a1ce49ebd321dc5b8ea086c254e"
RECOVERY_PLAN_SHA256 = "f4e6a498887d167caa2c7cf3f64b101ea2ae0a6b4e5eb98c547e094e37897f73"
SAMPLING_PLAN_SHA256 = "ea122ab31cfb28f03a8327b922e9661175f9241f708bc3bcc2baeb6259e54298"
ROUTES_PLAN_SHA256 = "c65605980d12f8c689bf9b92dbc9185e0f039bd9fc7f2594c73e1fa62ad42d53"
DEEPSEEK_PRIMARY_PLAN_SHA256 = "289384f77418c948fafc5f3fd0fa7072b7c38b66804a15759e9b7d2ba85b12f7"
DEEPSEEK_PRIMARY_PLAN_ID = "rq5_cloudrouter_deepseek_messages_primary_v1"
PARENT = Path("artifacts/protocol_amendments/rq5-api-cloudrouter-gemini38-prospective-v1.json")
SONNET_APPROVAL = Path(
    "artifacts/protocol_amendments/rq5-api-cloudrouter-sonnet46-prospective-v1.json"
)
PRIVATE = Path("artifacts/private/rq5_api/cloudrouter_synthetic_chat_contract_v1")
AUDIT = Path("artifacts/analysis/rq5_api/cloudrouter_synthetic_chat_contract_v1.json")
KNOWN_ERROR_CODES = {
    "invalid_api_key", "authentication_error", "insufficient_balance", "model_not_found",
    "invalid_request_error", "region_not_admitted", "USAGE_LIMIT_EXCEEDED", "rate_limit_exceeded",
    "group_not_allowed", "provider_error", "upstream_error", "not_found_error",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def dictionary(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def token_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def response_fields(
    response: httpx.Response, expected: set[str], *, protocol: str = "chat",
) -> dict:
    try:
        data = dictionary(response.json())
    except ValueError:
        data = {}
    reported_model = data.get("model")
    identity = isinstance(reported_model, str) and reported_model in expected
    model = (
        reported_model if isinstance(reported_model, str)
        and len(reported_model) <= 100
        and re.fullmatch(
            r"(?:models/)?(?:gpt|claude|deepseek|gemini)[A-Za-z0-9._-]*", reported_model,
        )
        else None
    )
    usage = dictionary(data.get("usage"))
    choices = data.get("choices")
    choice = dictionary(choices[0]) if isinstance(choices, list) and choices else {}
    message = dictionary(choice.get("message"))
    raw_content = message.get("content")
    finish = choice.get("finish_reason")
    reasoning_present = bool(message.get("reasoning_content"))
    prompt_tokens = token_count(usage.get("prompt_tokens"))
    completion_tokens = token_count(usage.get("completion_tokens"))
    cached_tokens = token_count(dictionary(usage.get("prompt_tokens_details")).get("cached_tokens"))
    if protocol == "messages":
        content = data.get("content")
        blocks = [dictionary(block) for block in content] if isinstance(content, list) else []
        raw_content = "".join(
            block["text"] for block in blocks
            if block.get("type") == "text" and isinstance(block.get("text"), str)
        )
        reasoning_present = any(
            block.get("type") in {"thinking", "redacted_thinking"} for block in blocks
        )
        finish = data.get("stop_reason")
        prompt_tokens = token_count(usage.get("input_tokens"))
        completion_tokens = token_count(usage.get("output_tokens"))
        cached_tokens = token_count(usage.get("cache_read_input_tokens"))
    parser_passed = False
    if response.status_code == 200 and isinstance(raw_content, str):
        try:
            parse_contract(raw_content)
            parser_passed = True
        except (ValueError, TypeError, KeyError):
            pass
    error = dictionary(data.get("error"))
    provider_code = next((
        error.get(key) for key in ("code", "type")
        if isinstance(error.get(key), str) and error[key] in KNOWN_ERROR_CODES
    ), None)
    return {
        "status": "PASS" if (
            response.status_code == 200 and identity and parser_passed
            and prompt_tokens is not None and completion_tokens is not None
        ) else "FAIL",
        "http_status": response.status_code,
        "provider_error_code": provider_code,
        "returned_model": model,
        "exact_model_identity": identity,
        "structured_parser_passed": parser_passed,
        "finish_reason": finish if isinstance(finish, str) and finish in {
            "stop", "length", "content_filter", "tool_calls",
            "end_turn", "max_tokens", "stop_sequence",
        } else None,
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "separate_reasoning_content_present": reasoning_present,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": token_count(dictionary(usage.get("completion_tokens_details")).get(
            "reasoning_tokens"
        )),
        "response_sha256": sha(response.content),
    }


def execute(plan: dict, credentials: dict, target: Path, client: httpx.Client) -> list[dict]:
    rows = []
    failed = set()
    canonical_deepseek_nonthinking = False
    for case in plan["requests"]:
        family, shape = case["family"], case["shape"]
        protocol = case.get("wire_protocol", "chat")
        failure_group = case.get("failure_group", family)
        row = {
            "family": family, "shape": shape, "requested_model": case["request"]["model"],
            "diagnostic_only": case.get("diagnostic_only", False),
            "wire_protocol": protocol,
        }
        if canonical_deepseek_nonthinking and case.get("skip_if_nonthinking_verified"):
            rows.append(row | {"status": "SKIPPED_CANONICAL_ROUTE_PASSED", "requests_attempted": 0})
            continue
        if failure_group in failed:
            rows.append(row | {"status": "SKIPPED_AFTER_GROUP_FAILURE", "requests_attempted": 0})
            continue
        key = credentials[case["key_field"]]
        label = f"{family}-{shape}"
        fixture = case["request"]
        row.update({
            "requests_attempted": 1,
            "started_at_utc": datetime.now(UTC).isoformat(),
            "payload_sha256": sha(json.dumps(fixture, sort_keys=True).encode("utf-8")),
            "requested_temperature": fixture.get("temperature"),
            "requested_thinking_mode": dictionary(fixture.get("thinking")).get("type"),
            "actual_cost_cny": None,
        })
        write_new(target / f"{label}.claim.json", row)
        started = time.monotonic()
        headers = {"Authorization": f"Bearer {key}"}
        if protocol == "messages":
            headers["anthropic-version"] = "2023-06-01"
        try:
            response = client.post(
                plan[f"{protocol}_endpoint"], headers=headers, json=fixture,
            )
        except httpx.HTTPError as exc:
            row.update(status="TRANSPORT_ERROR", error_class=type(exc).__name__)
        else:
            raw = target / f"{label}.response"
            with raw.open("xb") as stream:
                stream.write(response.content)
            row.update(response_fields(
                response, set(case["accepted_returned_model_ids"]), protocol=protocol,
            ))
            if (
                family == "deepseek" and protocol == "messages"
                and row["requested_model"] == row["returned_model"] == "deepseek-flash"
                and row["status"] == "PASS" and not row["separate_reasoning_content_present"]
            ):
                canonical_deepseek_nonthinking = True
        row["latency_seconds"] = round(time.monotonic() - started, 6)
        write_new(target / f"{label}.receipt.json", row)
        if row["status"] != "PASS":
            failed.add(failure_group)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--recovery", action="store_true")
    modes.add_argument("--sampling-diagnostic", action="store_true")
    modes.add_argument("--route-check", action="store_true")
    modes.add_argument("--deepseek-primary", action="store_true")
    args = parser.parse_args()
    plan_path, audit_path, private, expected_hash = PLAN, AUDIT, PRIVATE, PLAN_SHA256
    if args.recovery:
        plan_path = PLAN.with_suffix(".recovery.json")
        audit_path = AUDIT.with_suffix(".recovery.json")
        private = PRIVATE.with_name(f"{PRIVATE.name}_recovery")
        expected_hash = RECOVERY_PLAN_SHA256
    if args.sampling_diagnostic:
        plan_path = PLAN.with_suffix(".sampling.json")
        audit_path = AUDIT.with_suffix(".sampling.json")
        private = PRIVATE.with_name(f"{PRIVATE.name}_sampling")
        expected_hash = SAMPLING_PLAN_SHA256
    if args.route_check:
        plan_path = PLAN.with_suffix(".routes.json")
        audit_path = AUDIT.with_suffix(".routes.json")
        private = PRIVATE.with_name(f"{PRIVATE.name}_routes")
        expected_hash = ROUTES_PLAN_SHA256
    if args.deepseek_primary:
        plan_path = PLAN.with_name(f"{DEEPSEEK_PRIMARY_PLAN_ID}.json")
        audit_path = AUDIT.with_name(f"{DEEPSEEK_PRIMARY_PLAN_ID}.json")
        private = PRIVATE.with_name(DEEPSEEK_PRIMARY_PLAN_ID)
        expected_hash = DEEPSEEK_PRIMARY_PLAN_SHA256
    data = plan_path.read_bytes()
    plan = json.loads(data)
    env = load_env(Path(".env.local"))
    endpoint = cloudrouter_catalog_url(env.get("CLOUDROUTER_BASE_URL", "")).removesuffix("/models")
    if (
        sha(data) != expected_hash
        or plan["parent_amendment_sha256"] != sha(PARENT.read_bytes())
        or plan["chat_endpoint"] != endpoint + "/chat/completions"
        or plan["study_cells_authorized"] is not False
        or not all(env.get(row["key_field"], "").strip("'\"") for row in plan["requests"])
    ):
        raise ValueError("Frozen plan, deployment, or grouped credential configuration changed")
    if (args.recovery or args.sampling_diagnostic) and (
        plan["source_smoke_sha256"] != sha(AUDIT.read_bytes())
    ):
        raise ValueError("Initial synthetic receipts changed")
    if args.sampling_diagnostic and (
        plan["source_recovery_sha256"] != sha(AUDIT.with_suffix(".recovery.json").read_bytes())
    ):
        raise ValueError("Synthetic recovery receipts changed")
    if args.route_check and (
        plan["sonnet46_approval_sha256"] != sha(SONNET_APPROVAL.read_bytes())
        or plan["source_sampling_sha256"] != sha(AUDIT.with_suffix(".sampling.json").read_bytes())
        or plan["messages_endpoint"] != endpoint + "/messages"
    ):
        raise ValueError("Route-check deployment, approval, or sampling evidence changed")
    if args.deepseek_primary and (
        plan["parent_route_plan_sha256"] != sha(PLAN.with_suffix(".routes.json").read_bytes())
        or plan["parent_route_receipt_sha256"]
        != sha(AUDIT.with_suffix(".routes.json").read_bytes())
        or plan["messages_endpoint"] != endpoint + "/messages"
    ):
        raise ValueError("DeepSeek Messages deployment or route-check evidence changed")
    if audit_path.exists() or private.exists():
        raise FileExistsError("A prior attempt exists. Inspect its receipts before any new call.")
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "maximum_synthetic_calls": plan["max_calls"]}))
        return
    private.mkdir(parents=True, exist_ok=False)
    credentials = {row["key_field"]: env[row["key_field"]].strip("'\"") for row in plan["requests"]}
    with httpx.Client(timeout=50, trust_env=False, follow_redirects=False) as client:
        rows = execute(plan, credentials, private, client)
    passed = all(row["status"] == "PASS" for row in rows)
    result = "CHAT_CONTRACT_PASS" if passed else "CHAT_CONTRACT_PARTIAL_OR_FAILED"
    if args.recovery:
        result = "RECOVERY_EVALUATED_SYNTHETIC_ONLY"
    if args.sampling_diagnostic:
        result = "SAMPLING_DIAGNOSTIC_EVALUATED_SYNTHETIC_ONLY"
    if args.route_check:
        result = "ROUTE_CHECK_EVALUATED_SYNTHETIC_ONLY"
    if args.deepseek_primary:
        (row,) = rows
        passed = passed and row["separate_reasoning_content_present"] is False
        result = f"DEEPSEEK_PRIMARY_NONTHINKING_{'PASS' if passed else 'FAIL'}"
    write_new(audit_path, {
        "schema_version": 1,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "status": result,
        "plan_sha256": expected_hash,
        "requests_attempted": sum(row["requests_attempted"] for row in rows),
        "passed_checks": sum(row["status"] == "PASS" for row in rows),
        "passed_non_diagnostic_checks": sum(
            row["status"] == "PASS" and not row["diagnostic_only"] for row in rows
        ),
        "actual_account_cost_status": "AWAITING_PROVIDER_USAGE_RECONCILIATION",
        "study_cells_executed": 0,
        "rows": rows,
    })
    for row in rows:
        print(json.dumps({k: row.get(k) for k in (
            "family", "shape", "status", "http_status", "provider_error_code", "returned_model",
        )}), flush=True)


if __name__ == "__main__":
    main()
