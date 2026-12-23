"""Bind the two prospective RQ5 runners to the scoped CloudRouter budget."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import httpx

from scripts.rq5_cloudrouter_budget import BudgetStop, CloudRouterBudget, RateCeiling
from scripts.rq5_cloudrouter_windows_transport import WindowsTransport
from scripts.rq5_cloudrouter_wire import ORIGIN, ROUTES
from scripts.run_rq5_siliconflow_compatibility_smoke import load_env

SELECTION = (
    Path("artifacts/analysis/rq5_api") / "cloudrouter_balanced24_preflight_selection.20261214.json"
)
TRANSPORT = os.environ.get("TRACECALIB_CLOUDROUTER_TRANSPORT", "wsl_https_v1")
if TRANSPORT not in {"wsl_https_v1", "windows_https_recovery_v1"}:
    raise ValueError("Unknown CloudRouter transport scope")
PREPARED_STATE = Path("artifacts/private/rq5_cloudrouter_tranche01")
if TRANSPORT == "windows_https_recovery_v1":
    AUTHORIZATION = Path("artifacts/frozen/rq5_cloudrouter_windows_transport_recovery.v1.json")
    TOKEN_BUDGET = SELECTION.with_name("cloudrouter_windows_transport_recovery.20261215.json")
    STATE = PREPARED_STATE / "windows_transport_recovery_v1"
else:
    AUTHORIZATION = Path("artifacts/frozen/rq5_cloudrouter_tranche01_live_authorization.json")
    TOKEN_BUDGET = SELECTION.with_name("cloudrouter_token_budget.20261215.json")
    STATE = PREPARED_STATE
LIVE_CHECK = STATE / "live_transport_check.json"


@dataclass(frozen=True)
class AgentTransport:
    budget: CloudRouterBudget
    client: httpx.Client
    run_id: str
    model: str
    key: str
    primary_cap: int = 1024

    @property
    def probe_cap(self) -> int:
        return 4096 if self.model == "deepseek-flash" else self.primary_cap

    def complete(self, messages: list[dict], model: str, max_tokens: int | None = None) -> dict:
        if model != self.model or max_tokens not in (None, self.primary_cap, self.probe_cap):
            raise BudgetStop("Unexpected model or token limit for the bound CloudRouter cell")
        return self.budget.complete(
            self.client, {ROUTES[self.model][1]: self.key}, self.run_id, self.model,
            messages, 0.0, self.primary_cap if max_tokens is None else max_tokens,
        )


def _load(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_authorized_scope() -> tuple[dict, dict, str]:
    if not AUTHORIZATION.is_file():
        raise BudgetStop("CloudRouter account rates and live authorization have not been frozen")
    authorization, authorization_sha = _load(AUTHORIZATION)
    selection, selection_sha = _load(SELECTION)
    if (
        authorization.get("status") != "FROZEN_AUTHORIZED_AFTER_COST_GATE"
        or authorization.get("selection_sha256") != selection_sha
        or authorization.get("origin") != ORIGIN
        or authorization.get("privacy_and_scope_passed") is not True
        or authorization.get("provider_fallback") is not False
        or authorization.get("transport_mode", "wsl_https_v1") != TRANSPORT
    ):
        raise BudgetStop("Live authorization does not bind the study and required gates")
    if not authorization.get("input_sha256") or any(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() != sha
        for p, sha in authorization["input_sha256"].items()
    ):
        raise BudgetStop("Frozen CloudRouter account evidence is missing or changed")
    if selection.get("hard_ceiling_cny") != 424.96:
        raise BudgetStop("The frozen tranche cap changed")
    if authorization.get("account_usage_reconciled") is not True:
        if authorization.get("prior_exposure_method") != "OWNER_APPROVED_PUBLIC_TOKEN_ESTIMATE":
            raise BudgetStop("The prior usage control is missing")
        estimate, estimate_sha = _load(TOKEN_BUDGET)
        if (
            authorization["input_sha256"].get(TOKEN_BUDGET.as_posix()) != estimate_sha
            or estimate.get("selection_sha256") != selection_sha
            or estimate.get("budgeted_prior_cny") != authorization.get("prior_exposure_credits")
            or estimate.get("model_rate_ceilings") != authorization.get("public_rate_ceilings")
            or estimate.get("prior_actual_charges_cny") is not None
        ):
            raise BudgetStop("The owner-approved token estimate changed")
    return selection, authorization, authorization_sha


def open_budget(selection: dict, authorization: dict, scope_sha256: str) -> CloudRouterBudget:
    rate_source = (authorization["account_rate_ceilings"]
                   if authorization.get("account_usage_reconciled") is True
                   else authorization["public_rate_ceilings"])
    rates = {
        model_id: RateCeiling(
            row["prompt_token_limit"], Decimal(row["input_per_million"]),
            Decimal(row["output_per_million"]), Decimal(row["per_request"]),
        ) for model_id, row in rate_source.items()
    }
    if set(rates) != set(ROUTES):
        raise BudgetStop("The four frozen routes need account-specific rate ceilings")
    STATE.mkdir(parents=True, exist_ok=True)
    return CloudRouterBudget(
        STATE / "cost_guard.sqlite", scope_sha256, Decimal(str(selection["hard_ceiling_cny"])),
        Decimal(authorization["prior_exposure_credits"]), rates,
    )


def group_key(model: str) -> str:
    env = load_env(Path(".env.local"))
    key = env.get(ROUTES[model][1], "").strip("'\"")
    if not key or env.get("CLOUDROUTER_BASE_URL", "").strip("'\"/") != ORIGIN:
        raise BudgetStop("The expected CloudRouter group key or origin is unavailable")
    return key


def provider_client(timeout: float) -> httpx.Client:
    transport = WindowsTransport(timeout) if TRANSPORT == "windows_https_recovery_v1" else None
    return httpx.Client(
        timeout=timeout, follow_redirects=False, trust_env=False, transport=transport,
    )


def verify_live_check(scope_sha256: str) -> None:
    if not LIVE_CHECK.is_file():
        raise BudgetStop("The four-route live transport check has not passed")
    receipt, _ = _load(LIVE_CHECK)
    rows = receipt.get("routes", [])
    if (
        receipt.get("status") != "PASS"
        or receipt.get("authorization_sha256") != scope_sha256
        or receipt.get("study_cells_attempted") != 0
        or len(rows) != len(ROUTES)
        or {row.get("model") for row in rows} != set(ROUTES)
        or any(row.get("path") != ROUTES[row["model"]][0] for row in rows)
    ):
        raise BudgetStop("The live transport receipt is incomplete or changed")


def bind_transport(
    contract: dict, run_id: str, task: str, condition: str, agent: str, model: str,
) -> AgentTransport:
    selection, authorization, authorization_sha = load_authorized_scope()
    if contract.get("cloudrouter_launch_sha256") != authorization_sha:
        raise BudgetStop("Runner contract does not bind the live authorization")
    verify_live_check(authorization_sha)
    cells = [c for c in selection["cells"] if c["run_id"] == run_id]
    if len(cells) != 1 or tuple(
        cells[0][name] for name in ("instance_id", "condition", "agent", "model_id", "temperature")
    ) != (task, condition, agent, model, 0.0):
        raise BudgetStop("Runner request differs from its frozen prospective cell")
    request = contract["request_contract"]
    expected_probe = 4096 if model == "deepseek-flash" else 1024
    if (
        request["max_tokens"] != 1024 or request["stream"] is not False
        or request["confidence_probe_max_tokens"].get(
            cells[0]["family"], request["confidence_probe_max_tokens"]["default"],
        ) != expected_probe
    ):
        raise BudgetStop("Runner decoding budget differs from its frozen contract")
    key = group_key(model)
    budget = open_budget(selection, authorization, authorization_sha)
    client = provider_client(180.0)
    atexit.register(client.close)
    return AgentTransport(budget, client, run_id, model, key)


def guarded_response(binding: AgentTransport, payload: dict) -> httpx.Response:
    request = httpx.Request("POST", ORIGIN + ROUTES[binding.model][0])
    try:
        if payload["temperature"] != 0.0 or payload["stream"] is not False:
            raise BudgetStop("Unexpected CloudRouter decoding parameters")
        result = binding.complete(payload["messages"], payload["model"], payload["max_tokens"])
    except (BudgetStop, ValueError, KeyError, TypeError):
        # The attempt ledger preserves actual status and reserved exposure. This local
        # terminal status prevents the older wrappers from sending a second attempt.
        return httpx.Response(422, json={"error": {"message": "CloudRouter stop"}}, request=request)
    return httpx.Response(200, json=result, request=request)
