"""Reserve a conservative CloudRouter charge before each outbound attempt."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import httpx

from scripts.rq5_cloudrouter_wire import decode_response, encode_request, wire_request


class BudgetStop(RuntimeError):
    """The next call is ineligible, or a provider attempt needs reconciliation."""


def _microcredits(credits: Decimal) -> int:
    if not credits.is_finite() or credits < 0:
        raise ValueError("Expected a finite nonnegative credit amount")
    return int((credits * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class RateCeiling:
    """Account rate maxima across applicable tiers and cache dimensions."""

    prompt_token_limit: int
    input_per_million: Decimal
    output_per_million: Decimal
    per_request: Decimal

    def __post_init__(self) -> None:
        if type(self.prompt_token_limit) is not int or self.prompt_token_limit <= 0:
            raise ValueError("Expected a documented hard prompt token bound")
        for amount in (self.input_per_million, self.output_per_million, self.per_request):
            if not amount.is_finite() or amount < 0:
                raise ValueError("Expected finite nonnegative rate ceilings")
        if not self.input_per_million or not self.output_per_million:
            raise ValueError("The paid route requires both input and output rate evidence")

    def upper_charge(self, inputs: int, outputs: int) -> int:
        # Every prompt token gets the highest input/cache rate and every output token
        # gets the highest output rate. Retain any fixed fee and round up once.
        return _microcredits(
            (inputs * self.input_per_million + outputs * self.output_per_million) / 1_000_000
            + self.per_request
        )


class CloudRouterBudget:
    def __init__(
        self, path: Path, scope_hash: str, credit_cap: Decimal, prior_exposure: Decimal,
        rates: dict[str, RateCeiling],
    ) -> None:
        self.path = path
        # Round the available budget down. Pending exposure must never regain capacity.
        if not credit_cap.is_finite() or credit_cap <= 0:
            raise ValueError("Expected a finite positive credit cap")
        self.cap = int(credit_cap * 1_000_000)
        self.prior = _microcredits(prior_exposure)
        if self.cap > 424_960_000 or self.prior > self.cap or not rates:
            raise BudgetStop("Account exposure or study ceiling is ineligible")
        self.rates = dict(rates)
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS scope (
                       singleton INTEGER PRIMARY KEY, fingerprint TEXT,
                       cap INTEGER, prior INTEGER)""")
            rate_tuple = sorted((name, rate.prompt_token_limit, str(rate.input_per_million),
                                 str(rate.output_per_million), str(rate.per_request))
                                for name, rate in rates.items())
            fingerprint = hashlib.sha256(repr((scope_hash, rate_tuple)).encode()).hexdigest()
            scope = (fingerprint, self.cap, self.prior)
            db.execute("INSERT OR IGNORE INTO scope VALUES (1, ?, ?, ?)", scope)
            if db.execute("SELECT fingerprint, cap, prior FROM scope").fetchone() != scope:
                raise BudgetStop("Ledger is bound to different rate evidence or exposure")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                       id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, model TEXT NOT NULL,
                       request_sha256 TEXT NOT NULL, started_utc TEXT NOT NULL,
                       reserved_microcredits INTEGER NOT NULL, upper_microcredits INTEGER,
                       status TEXT NOT NULL, http_status INTEGER, latency_ms INTEGER,
                       input_tokens INTEGER, output_tokens INTEGER, provider_id TEXT UNIQUE,
                       response_sha256 TEXT)""")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _reserve(self, run_id: str, model: str, request: httpx.Request, upper: int) -> int:
        with self._transaction() as db:
            pending, used = db.execute("""SELECT COUNT(CASE WHEN status != 'verified' THEN 1 END),
                COALESCE(SUM(COALESCE(upper_microcredits, reserved_microcredits)), 0) FROM attempts
            """).fetchone()
            if pending or self.prior + used + upper > self.cap:
                raise BudgetStop("Unsettled attempt or insufficient capacity for the reservation")
            row = db.execute("""INSERT INTO attempts
                (run_id, model, request_sha256, started_utc, reserved_microcredits, status)
                VALUES (?, ?, ?, ?, ?, 'reserved')""", (
                run_id, model, hashlib.sha256(request.content).hexdigest(),
                datetime.now(UTC).isoformat(), upper,
            ))
            return int(row.lastrowid)

    def complete(
        self, client: httpx.Client, credentials: dict[str, str], run_id: str, model: str,
        messages: list[dict], temperature: float, max_tokens: int,
    ) -> dict:
        rate = self.rates[model]
        payload = encode_request(model, messages, temperature, max_tokens)
        request = wire_request(client, model, payload, credentials)
        attempt = self._reserve(
            run_id, model, request, rate.upper_charge(rate.prompt_token_limit, max_tokens),
        )
        started = time.monotonic()
        response = None
        try:
            response = client.send(request, follow_redirects=False)
            data = response.raise_for_status().json()
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object from the provider")
            result = decode_response(data, model, max_tokens)
            if len(result["id"]) > 128 or any(
                key and key in result["id"] for key in credentials.values()
            ):
                raise ValueError("Unexpected provider request identifier")
            inputs = result["usage"]["prompt_tokens"]
            outputs = result["usage"]["completion_tokens"]
            if inputs > rate.prompt_token_limit:
                raise ValueError("Usage exceeds the documented upper bound")
            with self._transaction() as db:
                db.execute("""UPDATE attempts SET status = 'verified', upper_microcredits = ?,
                    http_status = ?, latency_ms = ?, input_tokens = ?, output_tokens = ?,
                    provider_id = ?, response_sha256 = ? WHERE id = ?""", (
                    rate.upper_charge(inputs, outputs), response.status_code,
                    round((time.monotonic() - started) * 1000), inputs, outputs, result["id"],
                    hashlib.sha256(response.content).hexdigest(), attempt,
                ))
        except (httpx.HTTPError, ValueError, TypeError, KeyError, sqlite3.IntegrityError):
            with self._transaction() as db:
                db.execute("""UPDATE attempts SET status = 'unsettled', http_status = ?,
                    latency_ms = ?, response_sha256 = ? WHERE id = ?""", (
                    response.status_code if response is not None else None,
                    round((time.monotonic() - started) * 1000),
                    hashlib.sha256(response.content).hexdigest() if response is not None else None,
                    attempt,
                ))
            raise BudgetStop("Provider attempt retained for reconciliation") from None
        return result
