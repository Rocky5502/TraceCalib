"""Manifest-bound SiliconFlow transport and durable per-attempt budget accounting."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import yaml

from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes
from tracecalib.instrumentation.redaction import redact_text

ENDPOINT = "https://api.siliconflow.cn/v1/chat/completions"
PRICING = "configs/siliconflow_pricing_snapshot.yaml"
# Exact model pages and the provider's combined-context rule are cited in the preflight report.
CONTEXT_WINDOWS = {
    "deepseek-ai/DeepSeek-V4-Flash": 1_048_576,
    "Qwen/Qwen3.8-27B": 262_144,
    "zai-org/GLM-5.3": 1_048_576,
}


class TransportStop(RuntimeError):
    """A preflight, budget, transport, or provider stop. It is not an agent failure."""


def _rates(model: str, pricing: dict[str, Any]) -> dict[str, int]:
    # CNY per million tokens is numerically equal to micro-CNY per token.
    raw = pricing["models"][model]["budget_guard_rate"]
    rates = {key: Decimal(str(raw[key])) for key in ("input", "output", "cached_input")}
    if any(rate <= 0 or rate != int(rate) for key, rate in rates.items() if key != "cached_input"):
        raise ValueError("Expected positive whole-micro-CNY input and output rates")
    if not 0 <= rates["cached_input"] <= rates["input"]:
        raise ValueError("Cached rate must not exceed the uncached rate")
    # Round fractional micro-CNY cache rates up, conservatively.
    return {key: int(rate.to_integral_value(rounding=ROUND_CEILING)) for key, rate in rates.items()}


def _usage(payload: dict[str, Any], window: int, max_tokens: int) -> dict[str, int | None]:
    usage = payload["usage"]
    prompt = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    total = usage["total_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    counts = [prompt, completion, total, *(v for v in (cached, reasoning) if v is not None)]
    if (
        any(type(count) is not int or count < 0 for count in counts)
        or total != prompt + completion
        or (cached is not None and cached > prompt)
        or total > window
        or (
            reasoning is not None
            and (reasoning > completion or completion - reasoning > max_tokens)
        )
    ):
        raise ValueError("Inconsistent or over-limit provider usage")
    return {"prompt": prompt, "completion": completion, "cached": cached, "reasoning": reasoning}


class SiliconFlowTransport:
    """Send one exact-model request after reserving its maximum documented token cost."""

    def __init__(
        self,
        repo: Path,
        manifest_path: Path,
        ledger_path: Path,
        api_key: str,
        client: httpx.Client,
    ) -> None:
        manifest_bytes, digest = checked_bytes(manifest_path)
        manifest = json.loads(manifest_bytes)
        self.models = {cell["run_id"]: cell["model_id"] for cell in manifest["cells"]}
        if (
            manifest["status"] != "FROZEN_PREFLIGHT_REQUIRED"
            or manifest["schema_version"] != "rq5-siliconflow-bounded-tranche-v1"
            or manifest["cell_count"] != 18
            or len(self.models) != 18
            or len(manifest["cells"]) != 18
            or set(self.models.values()) != set(CONTEXT_WINDOWS)
            or manifest["fallback_allowed"]
            or manifest["original_api_main_membership"]
            or manifest["provider"]["base_url"] + manifest["provider"]["chat_endpoint"] != ENDPOINT
            or manifest["cost_ceiling_cny"] != 100
            or manifest["request_max_completion_tokens"] != 1024
            or any(cell["temperature"] != 0.0 for cell in manifest["cells"])
        ):
            raise ValueError("Unexpected SiliconFlow tranche contract")
        if not api_key:
            raise ValueError("SiliconFlow credential is missing")
        pricing_bytes, _ = checked_bytes(repo / PRICING, manifest["frozen_input_sha256"][PRICING])
        pricing = yaml.safe_load(pricing_bytes)
        self.rates = {model: _rates(model, pricing) for model in CONTEXT_WINDOWS}
        self.max_tokens = manifest["request_max_completion_tokens"]
        self.ceiling = manifest["cost_ceiling_cny"] * 1_000_000
        self.ledger_path = ledger_path
        self.api_key = api_key
        self.client = client
        with self._transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS contract (id INTEGER PRIMARY KEY, digest TEXT)")
            db.execute("INSERT OR IGNORE INTO contract VALUES (1, ?)", (digest,))
            if db.execute("SELECT digest FROM contract WHERE id = 1").fetchone() != (digest,):
                raise TransportStop("Ledger belongs to a different frozen manifest")
            db.execute(
                """CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, model TEXT NOT NULL,
                    request_sha256 TEXT NOT NULL, started_utc TEXT NOT NULL, completed_utc TEXT,
                    reserved_micros INTEGER NOT NULL, estimated_micros INTEGER,
                    status TEXT NOT NULL,
                    http_status INTEGER, latency_ms INTEGER, prompt INTEGER, completion INTEGER,
                    cached INTEGER, reasoning INTEGER, provider_id TEXT, response_sha256 TEXT,
                    returned_model TEXT, finish_reason TEXT, client_trace_id TEXT,
                    provider_trace_id TEXT
                )"""
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(attempts)")}
            for name in ("client_trace_id", "provider_trace_id"):
                if name not in columns:
                    db.execute(f"ALTER TABLE attempts ADD COLUMN {name} TEXT")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.ledger_path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _reserve(self, run_id: str, model: str, payload_hash: str, client_trace_id: str) -> int:
        # Treat every token in the full context, including reasoning, as high-rate usage.
        reserved = CONTEXT_WINDOWS[model] * max(self.rates[model].values())
        with self._transaction() as db:
            stopped, used = db.execute(
                """SELECT COUNT(CASE WHEN status != 'transport_ok' THEN 1 END),
                   COALESCE(SUM(COALESCE(estimated_micros, reserved_micros)), 0) FROM attempts"""
            ).fetchone()
            if stopped:
                raise TransportStop("An earlier attempt requires reconciliation")
            if used + reserved > self.ceiling:
                raise TransportStop("The next reservation would exceed the CNY 100 ceiling")
            row = db.execute(
                """INSERT INTO attempts
                (run_id, model, request_sha256, started_utc, reserved_micros, client_trace_id,
                 status)
                VALUES (?, ?, ?, ?, ?, ?, 'reserved')""",
                (
                    run_id,
                    model,
                    payload_hash,
                    datetime.now(UTC).isoformat(),
                    reserved,
                    client_trace_id,
                ),
            )
            return int(row.lastrowid)

    def _finish(
        self,
        attempt: int,
        status: str,
        started: float,
        response: httpx.Response | None = None,
        usage: dict[str, int | None] | None = None,
        estimate: int | None = None,
        provider_id: str | None = None,
        returned_model: str | None = None,
        finish_reason: str | None = None,
    ) -> None:
        provider_trace_id = (
            self._identifier(response.headers.get("x-siliconcloud-trace-id"))
            if response is not None
            else None
        )
        with self._transaction() as db:
            db.execute(
                """UPDATE attempts SET completed_utc = ?, status = ?, latency_ms = ?,
                http_status = ?, response_sha256 = ?, prompt = ?, completion = ?, cached = ?,
                reasoning = ?, estimated_micros = ?, provider_id = ?, returned_model = ?,
                finish_reason = ?, provider_trace_id = ? WHERE id = ?""",
                (
                    datetime.now(UTC).isoformat(),
                    status,
                    round((time.monotonic() - started) * 1000),
                    response.status_code if response is not None else None,
                    hashlib.sha256(response.content).hexdigest() if response is not None else None,
                    *(
                        (usage or {}).get(field)
                        for field in ("prompt", "completion", "cached", "reasoning")
                    ),
                    estimate,
                    provider_id,
                    returned_model,
                    finish_reason,
                    provider_trace_id,
                    attempt,
                ),
            )

    def _identifier(self, value: Any) -> str | None:
        if not isinstance(value, str) or not 1 <= len(value) <= 128:
            return None
        return value if redact_text(value, (self.api_key,)) == value else None

    def complete(self, run_id: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        model = self.models.get(run_id)
        if model is None:
            raise TransportStop("Run ID is absent from the frozen SiliconFlow tranche")
        if not messages or any(
            set(message) != {"role", "content"}
            or message["role"] not in {"system", "user", "assistant"}
            or not isinstance(message["content"], str)
            or redact_text(message["content"], (self.api_key,)) != message["content"]
            for message in messages
        ):
            raise TransportStop("Expected secret-free text chat messages")
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "stream": False,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode()
        client_trace_id = uuid4().hex
        attempt = self._reserve(run_id, model, hashlib.sha256(body).hexdigest(), client_trace_id)
        started = time.monotonic()
        try:
            response = self.client.post(
                ENDPOINT,
                content=body,
                follow_redirects=False,
                timeout=180,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "X-Trace-Id": client_trace_id,
                },
            )
        except httpx.HTTPError:
            self._finish(attempt, "transport_failure", started)
            raise TransportStop("SiliconFlow transport failure") from None
        if response.status_code != 200:
            self._finish(attempt, "provider_http_failure", started, response)
            raise TransportStop(f"SiliconFlow returned HTTP {response.status_code}")

        try:
            result = response.json()
            usage = _usage(result, CONTEXT_WINDOWS[model], self.max_tokens)
            rates = self.rates[model]
            prompt, completion, cached = (
                int(usage[key] or 0) for key in ("prompt", "completion", "cached")
            )
            estimate = (
                (prompt - cached) * rates["input"]
                + cached * rates["cached_input"]
                + completion * rates["output"]
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            self._finish(attempt, "provider_usage_invalid", started, response)
            raise TransportStop("SiliconFlow usage missing or inconsistent") from None

        provider_id = self._identifier(result.get("id"))
        returned_model = self._identifier(result.get("model"))
        if returned_model != model:
            self._finish(
                attempt,
                "provider_model_mismatch",
                started,
                response,
                usage,
                provider_id=provider_id,
                returned_model=returned_model,
            )
            raise TransportStop("SiliconFlow returned an unexpected model identity")

        choices = result.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
            or not isinstance(choices[0].get("message"), dict)
        ):
            self._finish(
                attempt,
                "provider_choices_invalid",
                started,
                response,
                usage,
                estimate,
                provider_id,
                returned_model,
            )
            raise TransportStop("SiliconFlow response has an unexpected choices structure")
        self._finish(
            attempt,
            "transport_ok",
            started,
            response,
            usage,
            estimate,
            provider_id,
            returned_model,
            self._identifier(choices[0].get("finish_reason")),
        )
        return result
