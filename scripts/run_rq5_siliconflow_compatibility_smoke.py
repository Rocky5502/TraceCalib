"""Run the frozen synthetic SiliconFlow model-by-agent compatibility smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from scripts.run_rq5_deepseek_canonical_compatibility_smoke import parse_contract


def digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        values[name.strip()] = value.strip()
    return values


def estimate_cost(
    model: str, input_tokens: int, output_tokens: int, cached_tokens: int, pricing: dict
) -> float:
    rates = pricing["models"][model]["budget_guard_rate"]
    uncached = max(0, input_tokens - cached_tokens)
    value = (
        uncached * float(rates["input"])
        + cached_tokens * float(rates["cached_input"])
        + output_tokens * float(rates["output"])
    ) / 1_000_000
    return round(value, 6)


def call(
    base_url: str, key: str, payload: dict[str, Any], timeout: float
) -> tuple[httpx.Response | None, int, str]:
    error = ""
    for attempt in range(1, 4):
        try:
            response = httpx.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
                timeout=timeout,
            )
            if (response.status_code == 429 or response.status_code >= 500) and attempt < 3:
                error = f"HTTP_{response.status_code}"
                time.sleep(2 ** (attempt - 1))
                continue
            return response, attempt, error
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            error = type(exc).__name__
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
    return None, 3, error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, default=Path(".env.local"))
    parser.add_argument(
        "--amendment",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/"
            "rq5-api-cn-siliconflow-family-breadth-v1.json"
        ),
    )
    parser.add_argument(
        "--pricing",
        type=Path,
        default=Path("configs/siliconflow_pricing_snapshot.yaml"),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("artifacts/analysis/rq5_api/siliconflow_compatibility_audit.json"),
    )
    parser.add_argument(
        "--private-dir",
        type=Path,
        default=Path("artifacts/private/rq5_api/siliconflow_compatibility"),
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    if args.audit.exists():
        raise FileExistsError(f"Refusing to overwrite terminal audit: {args.audit}")
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    pricing = yaml.safe_load(args.pricing.read_text(encoding="utf-8"))
    env = load_env(args.env_file)
    key = env.get("SILICONFLOW_API_KEY", "")
    if not key:
        raise ValueError("SILICONFLOW_API_KEY is not configured")
    if amendment.get("status") != "FROZEN_POST_CONFIRMATORY_CREDENTIAL_AND_SMOKE_GATED":
        raise ValueError("SiliconFlow amendment is not in its frozen pre-smoke state")

    base_url = amendment["provider"]["base_url"]
    models = [row["requested_model"] for row in amendment["models"]]
    agents = amendment["design"]["agents"]
    ceiling = float(pricing["budget"]["synthetic_smoke_hard_ceiling_cny"])
    system = (
        "Synthetic compatibility-only software-agent check. Return one JSON object only; "
        "do not use tools or external data."
    )
    fixture = (
        "A synthetic fixture.py has `def add(a, b): return a-b`. State the intended "
        "one-line correction. Return JSON with string field action and object confidence "
        "with numeric keys 25, 50, 75, 100 and values in [0,1]."
    )
    args.private_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    cumulative = 0.0

    for model in models:
        for agent in agents:
            if cumulative >= ceiling:
                raise RuntimeError("Synthetic-smoke hard cost ceiling reached")
            messages = [
                {
                    "role": "system",
                    "content": system
                    + (
                        " Use concise coding-agent language."
                        if agent == "mini_swe_agent"
                        else " Use localization-then-change language."
                    ),
                },
                {"role": "user", "content": fixture},
            ]
            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 256,
                "stream": False,
            }
            started_at = datetime.now(UTC)
            started = time.perf_counter()
            response, attempts, provider_error = call(base_url, key, payload, args.timeout)
            latency = time.perf_counter() - started
            data: dict[str, Any] = {}
            content = ""
            returned_model = "NOT_EXPOSED"
            http_status: int | str = ""
            input_tokens = output_tokens = cached_tokens = 0
            parser_status = "NOT_RUN"
            feature_contract: dict[str, Any] | None = None
            validity = "FAIL"
            if response is not None:
                http_status = response.status_code
                try:
                    data = response.json()
                except ValueError:
                    provider_error = f"HTTP_{response.status_code}_NON_JSON"
                if response.is_success and data.get("choices"):
                    content = str(data["choices"][0]["message"].get("content") or "")
                    returned_model = str(data.get("model") or "NOT_EXPOSED")
                    usage = data.get("usage") or {}
                    details = usage.get("prompt_tokens_details") or {}
                    input_tokens = int(usage.get("prompt_tokens") or 0)
                    output_tokens = int(usage.get("completion_tokens") or 0)
                    cached_tokens = int(details.get("cached_tokens") or 0)
                    try:
                        feature_contract = parse_contract(content)
                        parser_status = "PASS"
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        parser_status = f"FAIL_{type(exc).__name__}"
                        provider_error = "RESPONSE_PARSE_FAILURE"
                    if returned_model != model:
                        provider_error = "RETURNED_MODEL_IDENTITY_MISMATCH"
                    elif parser_status == "PASS":
                        validity = "PASS"
                        provider_error = ""
                elif not provider_error:
                    provider_error = f"HTTP_{response.status_code}"
            raw_path = args.private_dir / f"{digest([model, agent])[:16]}.json"
            raw_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            cost = estimate_cost(
                model, input_tokens, output_tokens, cached_tokens, pricing
            )
            cumulative += cost
            rows.append(
                {
                    "provider": "siliconflow",
                    "requested_model": model,
                    "returned_model": returned_model,
                    "agent": agent,
                    "api_access_timestamp": started_at.isoformat(),
                    "prompt_hash": digest(messages),
                    "configuration_hash": digest(
                        {key_: value for key_, value in payload.items() if key_ != "messages"}
                    ),
                    "http_status": http_status,
                    "retry_count": attempts - 1,
                    "parser_status": parser_status,
                    "validity": validity,
                    "provider_error": provider_error,
                    "input_tokens": input_tokens,
                    "cached_tokens": cached_tokens,
                    "output_tokens": output_tokens,
                    "latency_seconds": round(latency, 3),
                    "estimated_cost_cny": cost,
                    "response_sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "raw_response_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                    "common_black_box_feature_contract": feature_contract,
                    "sealed_test_accessed": False,
                }
            )

    status = (
        "PASS"
        if len(rows) == 6 and all(row["validity"] == "PASS" for row in rows)
        else "FAIL_STOP_FOR_SCIENTIFIC_REVIEW"
    )
    audit = {
        "schema_version": 1,
        "status": status,
        "scope": "synthetic_compatibility_only_non_inferential",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "amendment_id": amendment["amendment_id"],
        "sealed_test_accessed": False,
        "study_cells_executed": 0,
        "secret_recorded": False,
        "estimated_total_cost_cny": round(cumulative, 6),
        "hard_ceiling_cny": ceiling,
        "calls": rows,
        "acceptance": {
            "six_model_agent_calls": len(rows) == 6,
            "endpoint_accepts_requests": all(row["http_status"] == 200 for row in rows),
            "returned_identity_exact": all(
                row["returned_model"] == row["requested_model"] for row in rows
            ),
            "both_agent_transports_per_model": all(
                {row["agent"] for row in rows if row["requested_model"] == model}
                == set(agents)
                for model in models
            ),
            "response_parsing": all(row["parser_status"] == "PASS" for row in rows),
            "common_feature_reconstruction": all(
                row["common_black_box_feature_contract"] for row in rows
            ),
            "token_cost_latency_logging": all(
                row["input_tokens"] >= 0
                and row["output_tokens"] >= 0
                and row["latency_seconds"] > 0
                for row in rows
            ),
            "cost_ceiling_respected": cumulative <= ceiling,
        },
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": status,
                "calls": len(rows),
                "estimated_cost_cny": round(cumulative, 6),
                "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
            }
        )
    )
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
