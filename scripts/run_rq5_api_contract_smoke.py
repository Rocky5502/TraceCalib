from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

LEDGER_FIELDS = [
    "run_id",
    "protocol_id",
    "phase",
    "provider",
    "requested_model",
    "returned_model",
    "started_at_utc",
    "completed_at_utc",
    "system_prompt_sha256",
    "user_prompt_sha256",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "latency_seconds",
    "attempt_count",
    "http_status",
    "status",
    "provider_error",
    "request_id",
    "system_fingerprint",
    "estimated_charge_cny",
    "actual_charge_cny",
    "response_sha256",
    "response_contract_match",
]


def load_secret(path: Path) -> str:
    """Read one unlabeled secret without ever returning it in diagnostics."""
    values = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    values = [value for value in values if value and not value.startswith("#")]
    if len(values) != 1 or "=" in values[0]:
        raise ValueError("Gateway key file must contain one unlabeled value")
    return values[0]


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def estimate_cny(
    model: str, input_tokens: int, output_tokens: int, pricing: dict[str, Any]
) -> float:
    spec = pricing["models"][model]
    native = (
        input_tokens * float(spec["input_per_million"])
        + output_tokens * float(spec["output_per_million"])
    ) / 1_000_000
    native *= float(spec.get("billing_multiplier", 1.0))
    if spec["currency"] == "USD":
        native *= float(pricing["usd_to_cny_budget_rate"])
    return round(native, 6)


def call_with_retries(
    *, base_url: str, key: str, payload: dict[str, Any], timeout: float
) -> tuple[httpx.Response | None, int, str]:
    last_error = ""
    for attempt in range(1, 4):
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=payload,
                )
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP_{response.status_code}"
                if attempt < 3:
                    time.sleep(2 ** (attempt - 1))
                    continue
            return response, attempt, last_error
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = type(exc).__name__
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
                continue
    return None, 3, last_error


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen one-call-per-family API contract smoke"
    )
    parser.add_argument(
        "--freeze", type=Path, default=Path("artifacts/frozen/rq5_api_execution_protocol.json")
    )
    parser.add_argument("--pricing", type=Path, default=Path("configs/api_pricing_snapshot.yaml"))
    parser.add_argument(
        "--secret-scan", type=Path, default=Path("artifacts/rq5_api_preflight_secret_scan.json")
    )
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument(
        "--ledger", type=Path, default=Path("artifacts/analysis/rq5_api/api_cost_ledger.csv")
    )
    parser.add_argument(
        "--private-dir", type=Path, default=Path("artifacts/private/rq5_api/contract_smoke")
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    pricing = yaml.safe_load(args.pricing.read_text(encoding="utf-8"))
    secret_scan = json.loads(args.secret_scan.read_text(encoding="utf-8"))
    if frozen.get("status") != "FROZEN" or not secret_scan.get("passed"):
        raise SystemExit("freeze or secret-scan gate failed")
    key = load_secret(args.key_file)
    rows = read_rows(args.ledger)
    already = {
        row["requested_model"]
        for row in rows
        if row.get("phase") == "contract_smoke" and row.get("status") == "VALID"
    }
    cumulative = sum(float(row.get("estimated_charge_cny") or 0) for row in rows)
    smoke = frozen["smoke"]
    smoke_spend = sum(
        float(row.get("estimated_charge_cny") or 0)
        for row in rows
        if row.get("phase") == "contract_smoke"
    )

    for family, model in frozen["models"].items():
        if model in already:
            continue
        if smoke_spend >= float(smoke["hard_ceiling_cny"]):
            raise SystemExit("contract-smoke cost ceiling reached")
        if cumulative >= float(frozen["budget"]["hard_ceiling_cny"]):
            raise SystemExit("RQ5 API hard cost ceiling reached")
        run_id = f"rq5-smoke-{family}-{uuid.uuid4().hex[:12]}"
        started = datetime.now(UTC)
        request_payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": smoke["system_prompt"]},
                {"role": "user", "content": smoke["user_prompt"]},
            ],
            "temperature": smoke["temperature"],
            "max_tokens": smoke["max_tokens"],
            "stream": smoke["stream"],
        }
        response, attempts, provider_error = call_with_retries(
            base_url=frozen["gateway"]["base_url"],
            key=key,
            payload=request_payload,
            timeout=args.timeout,
        )
        completed = datetime.now(UTC)
        data: dict[str, Any] = {}
        content = ""
        http_status = response.status_code if response is not None else ""
        status = "INFRASTRUCTURE_FAILURE"
        request_id = "NOT_EXPOSED"
        returned_model = "NOT_EXPOSED"
        fingerprint = "NOT_EXPOSED"
        input_tokens = output_tokens = cached_tokens = 0
        if response is not None:
            request_id = response.headers.get("x-request-id", "NOT_EXPOSED")
            try:
                data = response.json()
            except ValueError:
                provider_error = f"HTTP_{response.status_code}_NON_JSON"
            if response.is_success and data.get("choices"):
                try:
                    content = str(data["choices"][0]["message"].get("content", ""))
                    usage = data.get("usage", {})
                    input_tokens = int(usage.get("prompt_tokens") or 0)
                    output_tokens = int(usage.get("completion_tokens") or 0)
                    details = usage.get("prompt_tokens_details") or {}
                    cached_tokens = int(details.get("cached_tokens") or 0)
                    returned_model = str(data.get("model") or "NOT_EXPOSED")
                    request_id = str(data.get("id") or request_id)
                    fingerprint = str(data.get("system_fingerprint") or "NOT_EXPOSED")
                    if content.strip() == smoke["required_response"]:
                        status = "VALID"
                        provider_error = ""
                    elif not content.strip():
                        provider_error = "EMPTY_CONTENT"
                    else:
                        provider_error = "RESPONSE_CONTRACT_MISMATCH"
                except (KeyError, TypeError, ValueError) as exc:
                    provider_error = f"SCHEMA_{type(exc).__name__}"
            elif not provider_error:
                provider_error = f"HTTP_{response.status_code}"
        charge = estimate_cny(model, input_tokens, output_tokens, pricing)
        smoke_spend += charge
        cumulative += charge
        safe_envelope = {
            "run_id": run_id,
            "provider": family,
            "requested_model": model,
            "returned_model": returned_model,
            "started_at_utc": started.isoformat(),
            "completed_at_utc": completed.isoformat(),
            "http_status": http_status,
            "status": status,
            "attempt_count": attempts,
            "provider_error": provider_error,
            "request_id": request_id,
            "system_fingerprint": fingerprint,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_tokens": cached_tokens,
            },
            "estimated_charge_cny": charge,
            "response_sha256": sha256_text(content),
            "response_text": content,
            "raw_provider_response": data,
            "response_contract_match": content.strip() == smoke["required_response"],
            "secret_recorded": False,
        }
        atomic_json(args.private_dir / f"{run_id}.json", safe_envelope)
        rows.append(
            {
                "run_id": run_id,
                "protocol_id": frozen["protocol_id"],
                "phase": "contract_smoke",
                "provider": family,
                "requested_model": model,
                "returned_model": returned_model,
                "started_at_utc": started.isoformat(),
                "completed_at_utc": completed.isoformat(),
                "system_prompt_sha256": smoke["system_prompt_sha256"],
                "user_prompt_sha256": smoke["user_prompt_sha256"],
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_tokens": cached_tokens,
                "latency_seconds": round((completed - started).total_seconds(), 3),
                "attempt_count": attempts,
                "http_status": http_status,
                "status": status,
                "provider_error": provider_error,
                "request_id": request_id,
                "system_fingerprint": fingerprint,
                "estimated_charge_cny": f"{charge:.6f}",
                "actual_charge_cny": "NOT_EXPOSED",
                "response_sha256": sha256_text(content),
                "response_contract_match": str(
                    content.strip() == smoke["required_response"]
                ).lower(),
            }
        )
        write_rows(args.ledger, rows)
        print(
            json.dumps(
                {
                    "provider": family,
                    "model": model,
                    "status": status,
                    "attempts": attempts,
                    "estimated_charge_cny": charge,
                }
            )
        )

    valid = sum(
        row.get("phase") == "contract_smoke" and row.get("status") == "VALID" for row in rows
    )
    if valid != len(frozen["models"]):
        raise SystemExit(f"contract smoke incomplete: {valid}/{len(frozen['models'])} valid")


if __name__ == "__main__":
    main()
