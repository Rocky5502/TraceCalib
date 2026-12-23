import json

import httpx
import pytest

from scripts import check_rq5_cloudrouter_live as live
from scripts import rq5_cloudrouter_agent_wiring as wiring
from scripts.rq5_cloudrouter_budget import BudgetStop
from scripts.rq5_cloudrouter_wire import ROUTES


def test_paid_check_stops_before_reading_credentials_without_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(wiring, "AUTHORIZATION", tmp_path / "absent.json")
    monkeypatch.setattr(wiring, "group_key", lambda _: pytest.fail("Read key before authorization"))
    with pytest.raises(BudgetStop, match="account rates"):
        live.run("dry-plan-fixture")


def test_live_receipt_must_bind_all_four_models_to_the_authorized_routes(tmp_path, monkeypatch):
    path = tmp_path / "live.json"
    monkeypatch.setattr(wiring, "LIVE_CHECK", path)
    rows = [{"model": model, "path": route} for model, (route, _) in ROUTES.items()]
    receipt = {
        "status": "PASS", "authorization_sha256": "fixture", "routes": rows,
        "study_cells_attempted": 0,
    }
    path.write_text(json.dumps(receipt), encoding="utf-8")
    wiring.verify_live_check("fixture")
    with pytest.raises(BudgetStop, match="incomplete or changed"):
        wiring.verify_live_check("another-authorization")
    rows[0]["path"] = "/wrong-route"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(BudgetStop, match="incomplete or changed"):
        wiring.verify_live_check("fixture")


def test_live_check_makes_one_guarded_synthetic_call_per_exact_route(tmp_path, monkeypatch):
    selection = {"cell_count": 24, "hard_ceiling_cny": 424.96}
    authorization = {
        "selection_sha256": "selection-fixture", "prior_exposure_credits": "0.1",
        "account_usage_reconciled": True,
        "account_rate_ceilings": {
            model: {"prompt_token_limit": 100_000, "input_per_million": "1",
                    "output_per_million": "2", "per_request": "0"} for model in ROUTES
        },
    }
    plan_sha = live.write_new(tmp_path / "dry_plan.json", {
        "status": "DRY_PLAN_ONLY", "selection_sha256": "selection-fixture", "cells": [{}] * 24,
    })
    authorization["prepared_plan_sha256"] = plan_sha
    monkeypatch.setattr(live, "PREPARATION", tmp_path)
    monkeypatch.setattr(live, "CHECK_CLAIM", tmp_path / "claim.json")
    monkeypatch.setattr(wiring, "STATE", tmp_path)
    monkeypatch.setattr(wiring, "LIVE_CHECK", tmp_path / "receipt.json")
    monkeypatch.setattr(
        wiring, "load_authorized_scope", lambda: (selection, authorization, "auth-fixture"),
    )
    monkeypatch.setattr(wiring, "group_key", lambda model: f"fixture-{model}")
    seen = []

    def provider(request):
        payload = json.loads(request.content)
        model = payload["model"]
        assert request.url.path == ROUTES[model][0]
        assert request.headers["Authorization"] == f"Bearer fixture-{model}"
        assert payload["messages"] == [{"role": "user", "content": live.PROMPT}]
        seen.append(model)
        content = '{"ready":true}'
        if model == "deepseek-flash":
            return httpx.Response(200, json={
                "id": model, "model": model, "stop_reason": "end_turn",
                "content": [{"type": "text", "text": content}],
                "usage": {"input_tokens": 14, "output_tokens": 5},
            })
        return httpx.Response(200, json={
            "id": model, "model": model,
            "choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 14, "completion_tokens": 5},
        })

    client_type = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_type(
        **(kwargs | {"transport": httpx.MockTransport(provider)}),
    ))
    receipt = live.run(plan_sha)
    assert receipt["study_cells_attempted"] == 0 and seen == list(ROUTES)
    wiring.verify_live_check("auth-fixture")
    with pytest.raises(BudgetStop, match="already started"):
        live.run(plan_sha)
    assert seen == list(ROUTES)
