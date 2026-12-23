from contextlib import closing
from decimal import Decimal
from sqlite3 import connect

import httpx
import pytest

from scripts import rq5_cloudrouter_agent_wiring as wiring
from scripts.rq5_cloudrouter_budget import BudgetStop, CloudRouterBudget, RateCeiling

MODEL = "deepseek-flash"
RATES = {MODEL: RateCeiling(1_000, Decimal("1.3"), Decimal("3"), Decimal("0.0000005"))}
HISTORY = [{"role": "user", "content": "fixture"}]


def complete(budget, client):
    return budget.complete(client, {"DEEPSEEK_API_KEY": "fixture-key"},
                           "fixture-run", MODEL, HISTORY, 0.0, 1024)


def valid(provider_id="fixture-1"):
    return httpx.Response(200, json={
        "id": provider_id, "model": MODEL, "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "answer"}],
        "usage": {"input_tokens": 3, "output_tokens": 4},
    })


def test_reservation_precedes_transmission_and_keeps_prior_exposure(tmp_path):
    db_path = tmp_path / "cap.sqlite"
    cap, prior = Decimal("0.010"), Decimal("0.0056")
    budget = CloudRouterBudget(db_path, "fixture", cap, prior, RATES)

    def handler(_request):
        with closing(connect(db_path)) as db:
            assert db.execute("SELECT status, reserved_microcredits FROM attempts").fetchone() == (
                "reserved", 4373,
            )
        return valid()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        complete(budget, client)
    with closing(connect(db_path)) as db:
        assert db.execute(
            "SELECT status, upper_microcredits FROM attempts"
        ).fetchone() == ("verified", 17)
    with pytest.raises(BudgetStop, match="different rate evidence"):
        CloudRouterBudget(db_path, "fixture", cap, Decimal("0"), RATES)

    limited = CloudRouterBudget(
        tmp_path / "limited.sqlite", "limits", cap, Decimal("0.0057"), RATES,
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("Sent above cap"))) as c:
        with pytest.raises(BudgetStop, match="insufficient capacity"):
            complete(limited, c)


@pytest.mark.parametrize("fault", ["timeout", "redirect", "wrong_model", "malformed"])
def test_unknown_charge_preserves_full_reservation_and_stops_before_retry(tmp_path, fault):
    db_path = tmp_path / "cap.sqlite"
    cap = Decimal("1")
    budget = CloudRouterBudget(db_path, "fixture", cap, Decimal("0"), RATES)
    calls = []

    def handler(request):
        calls.append(request)
        if fault == "timeout":
            raise httpx.ReadTimeout("fixture", request=request)
        if fault == "redirect":
            return httpx.Response(307, headers={"location": "https://invalid.example/other"})
        if fault == "malformed":
            return httpx.Response(200, json=[])
        data = valid().json()
        return httpx.Response(200, json=data | {"model": "deepseek-v4-flash"})

    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        with pytest.raises(BudgetStop, match="reconciliation"):
            complete(budget, client)
        resumed = CloudRouterBudget(db_path, "fixture", cap, Decimal("0"), RATES)
        with pytest.raises(BudgetStop, match="Unsettled attempt"):
            complete(resumed, client)
    assert len(calls) == 1
    with closing(connect(db_path)) as db:
        assert db.execute(
            "SELECT status, reserved_microcredits, upper_microcredits FROM attempts"
        ).fetchone() == ("unsettled", 4373, None)


def test_live_binding_refuses_before_reading_any_key_without_frozen_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(wiring, "AUTHORIZATION", tmp_path / "absent.json")
    monkeypatch.setattr(wiring, "load_env", lambda _: pytest.fail("Key read before authorization"))
    with pytest.raises(BudgetStop, match="account rates"):
        wiring.bind_transport({}, "attempt", "task", "clean", "agentless", MODEL)
