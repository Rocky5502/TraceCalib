from __future__ import annotations

from scripts.freeze_rq5_api_execution import sha256_bytes, validate


def test_validate_accepts_consistent_freeze_inputs() -> None:
    config = {
        "status": "FROZEN_FOR_BILLABLE_SMOKE_AND_SECONDARY_RQ5_VALIDATION",
        "models": {"openai": "exact-model"},
        "budget": {"hard_ceiling_cny": 10.0},
    }
    candidate = {"validation": {"passed": True}, "instance_ids": [f"task-{i}" for i in range(20)]}
    provider = {
        "openai_compatible_gateway": {"authenticated": True},
        "candidate_endpoints": {"openai": {"model_id": "exact-model", "exact_id_available": True}},
    }
    budget = {"totals": {"reserved_budget_cny": 10.0}}
    assert validate(config, candidate, provider, budget, {"passed": True}) == []


def test_validate_fails_closed_on_model_or_secret_gate() -> None:
    config = {
        "status": "FROZEN_FOR_BILLABLE_SMOKE_AND_SECONDARY_RQ5_VALIDATION",
        "models": {"openai": "exact-model"},
        "budget": {"hard_ceiling_cny": 10.0},
    }
    candidate = {"validation": {"passed": True}, "instance_ids": [f"task-{i}" for i in range(20)]}
    provider = {
        "openai_compatible_gateway": {"authenticated": True},
        "candidate_endpoints": {"openai": {"model_id": "other", "exact_id_available": True}},
    }
    errors = validate(
        config, candidate, provider, {"totals": {"reserved_budget_cny": 10.0}}, {"passed": False}
    )
    assert any("exact model unavailable" in item for item in errors)
    assert any("secret scan" in item for item in errors)
    assert sha256_bytes(b"stable") == sha256_bytes(b"stable")
