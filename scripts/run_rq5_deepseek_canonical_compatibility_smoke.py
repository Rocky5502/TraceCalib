"""Two-call, synthetic, outcome-blind DeepSeek canonical-endpoint compatibility smoke."""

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
import yaml


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_hash(value: object) -> str:
    return sha_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


def load_secret(path: Path) -> str:
    values = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    values = [value for value in values if value and not value.startswith("#")]
    if len(values) != 1 or "=" in values[0]:
        raise ValueError("Gateway key file must contain one unlabeled value")
    return values[0]


def parse_contract(content: str) -> dict[str, Any]:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    data = json.loads(text)
    confidences = data.get("confidence")
    if not isinstance(confidences, dict) or set(confidences) != {"25", "50", "75", "100"}:
        raise ValueError("Missing four confidence checkpoints")
    values = {key: float(value) for key, value in confidences.items()}
    if not all(0.0 <= value <= 1.0 for value in values.values()):
        raise ValueError("Confidence outside [0,1]")
    action = str(data.get("action") or "").strip()
    if not action:
        raise ValueError("Missing action")
    return {"action_sha256": sha_text(action), "confidence": values}


def estimate_cny(model: str, input_tokens: int, output_tokens: int, pricing: dict) -> float:
    spec = pricing["models"][model]
    value = (input_tokens * float(spec["input_per_million"]) + output_tokens * float(spec["output_per_million"])) / 1_000_000
    return round(value * float(spec.get("billing_multiplier", 1.0)), 6)


def call(base_url: str, key: str, payload: dict, timeout: float) -> tuple[httpx.Response | None, int, str]:
    error = ""
    for attempt in range(1, 4):
        try:
            response = httpx.post(f"{base_url.rstrip('/')}/chat/completions", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, json=payload, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                error = f"HTTP_{response.status_code}"
                if attempt < 3:
                    time.sleep(2 ** (attempt - 1)); continue
            return response, attempt, error
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            error = type(exc).__name__
            if attempt < 3:
                time.sleep(2 ** (attempt - 1)); continue
    return None, 3, error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=Path("artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.v1.json"))
    parser.add_argument("--amendment", type=Path, default=Path("artifacts/protocol_amendments/rq5-api-deepseek-canonical-endpoint.v1.json"))
    parser.add_argument("--pricing", type=Path, default=Path("configs/api_pricing_snapshot.deepseek-canonical-endpoint.v1.yaml"))
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument("--private-dir", type=Path, default=Path("artifacts/private/rq5_api/deepseek_canonical_smoke"))
    parser.add_argument("--audit", type=Path, default=Path("artifacts/analysis/rq5_api/deepseek_canonical_compatibility_audit.json"))
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    if args.audit.exists():
        raise FileExistsError(f"Refusing to overwrite terminal smoke audit: {args.audit}")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    pricing = yaml.safe_load(args.pricing.read_text(encoding="utf-8"))
    if protocol.get("compatibility_smoke_status") != "REQUIRED_NOT_RUN" or protocol.get("main_execution_authorized") is not False:
        raise ValueError("Canonical endpoint is not in the pre-smoke frozen state")
    if amendment.get("status") != "FROZEN_AUTHORIZED_PROSPECTIVE_COMPATIBILITY_SMOKE_REQUIRED":
        raise ValueError("Canonical endpoint amendment is not frozen")
    model = protocol["models"]["deepseek"]
    served = protocol["provider_specific_amendments"]["deepseek"]["documented_served_model"]
    accepted = set(protocol["accepted_returned_model_ids"]["deepseek"])
    key = load_secret(args.key_file)
    args.private_dir.mkdir(parents=True, exist_ok=True)
    task = "synthetic-compatibility-fixture-no-benchmark-outcome"
    system = "Compatibility-only software-agent transport check. Return one JSON object only; do not use tools or external data."
    common = "For a synthetic file fixture.py containing def add(a,b): return a-b, state the intended one-line correction. Return JSON with string field action and object confidence with numeric keys 25, 50, 75, 100 and values in [0,1]."
    requests = [
        ("mini_swe_agent", system + " Use concise coding-agent language.", common),
        ("agentless", system + " Use localization-then-repair-plan language.", common),
    ]
    rows = []
    for agent, system_prompt, user_prompt in requests:
        payload = {"model": model, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], "temperature": 0.0, "max_tokens": 512, "stream": False}
        if agent == "agentless":
            payload["thinking"] = {"type": "disabled"}
        started_at = datetime.now(UTC); started = time.perf_counter()
        response, attempts, transport_error = call(protocol["request_contract"].get("base_url", "https://api.zhizengzeng.com/v1") if "base_url" in protocol["request_contract"] else "https://api.zhizengzeng.com/v1", key, payload, args.timeout)
        latency = time.perf_counter() - started
        data: dict[str, Any] = {}
        content = ""; parser_status = "NOT_RUN"; validity = "FAIL"; provider_error = transport_error
        returned_model = "NOT_EXPOSED"; input_tokens = output_tokens = cached_tokens = reasoning_tokens = 0; http_status: int | str = ""
        feature_contract: dict[str, Any] | None = None
        if response is not None:
            http_status = response.status_code
            try:
                data = response.json()
            except ValueError:
                provider_error = f"HTTP_{response.status_code}_NON_JSON"
            if response.is_success and data.get("choices"):
                content = str(data["choices"][0].get("message", {}).get("content") or "")
                returned_model = str(data.get("model") or "NOT_EXPOSED")
                usage = data.get("usage") or {}; details = usage.get("prompt_tokens_details") or {}; completion = usage.get("completion_tokens_details") or {}
                input_tokens = int(usage.get("prompt_tokens") or 0); output_tokens = int(usage.get("completion_tokens") or 0)
                cached_tokens = int(details.get("cached_tokens") or 0); reasoning_tokens = int(completion.get("reasoning_tokens") or 0)
                try:
                    feature_contract = parse_contract(content); parser_status = "PASS"
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    parser_status = f"FAIL_{type(exc).__name__}"; provider_error = "RESPONSE_PARSE_FAILURE"
                if returned_model not in accepted:
                    provider_error = "RETURNED_MODEL_IDENTITY_OUTSIDE_FROZEN_ACCEPTANCE"
                elif parser_status == "PASS":
                    validity = "PASS"; provider_error = ""
            elif not provider_error:
                provider_error = f"HTTP_{response.status_code}"
        raw_path = args.private_dir / f"{agent}_response.json"
        raw_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        config_for_hash = {key_: value for key_, value in payload.items() if key_ != "messages"}
        rows.append({
            "provider": "zhizengzeng_gateway/deepseek", "requested_model": model,
            "returned_model": returned_model, "documented_served_model": served,
            "api_access_timestamp": started_at.isoformat(), "protocol_version": protocol["protocol_id"],
            "amendment_id": amendment["amendment_id"], "prompt_hash": canonical_hash(payload["messages"]),
            "configuration_hash": canonical_hash(config_for_hash), "agent": agent, "task": task,
            "condition": "compatibility_only", "retry_count": attempts - 1, "parser_status": parser_status,
            "validity": validity, "input_tokens": input_tokens, "cached_tokens": cached_tokens,
            "output_tokens": output_tokens, "reasoning_tokens": reasoning_tokens,
            "latency_seconds": round(latency, 3), "estimated_cost_cny": estimate_cny(model, input_tokens, output_tokens, pricing),
            "provider_error": provider_error, "http_status": http_status,
            "response_sha256": sha_text(content), "raw_response_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "common_black_box_feature_contract": feature_contract,
            "thinking_disabled": agent == "agentless", "sealed_test_accessed": False,
        })
    status = "PASS" if all(row["validity"] == "PASS" for row in rows) else "FAIL_STOP_FOR_SCIENTIFIC_REVIEW"
    audit = {
        "schema_version": 1, "status": status, "scope": "compatibility_only_non_inferential",
        "completed_at_utc": datetime.now(UTC).isoformat(), "sealed_test_accessed": False,
        "main_cells_executed": 0, "calls": rows,
        "acceptance": {
            "endpoint_accepts_requests": all(row["http_status"] == 200 for row in rows),
            "returned_identity_recorded": all(bool(row["returned_model"]) for row in rows),
            "mini_swe_agent_transport": rows[0]["validity"] == "PASS",
            "agentless_transport": rows[1]["validity"] == "PASS",
            "agentless_thinking_disabled": rows[1]["thinking_disabled"],
            "response_parsing": all(row["parser_status"] == "PASS" for row in rows),
            "common_black_box_feature_reconstruction": all(row["common_black_box_feature_contract"] for row in rows),
            "token_cost_latency_logging": all(row["input_tokens"] >= 0 and row["output_tokens"] >= 0 and row["latency_seconds"] > 0 for row in rows),
        },
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(), "calls": len(rows)}))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
