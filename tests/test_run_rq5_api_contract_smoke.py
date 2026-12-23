from __future__ import annotations

from scripts.run_rq5_api_contract_smoke import estimate_cny


def test_estimate_cny_applies_usd_conversion_and_multiplier() -> None:
    pricing = {
        "usd_to_cny_budget_rate": 7.2,
        "models": {
            "model": {
                "currency": "USD",
                "input_per_million": 2.0,
                "output_per_million": 10.0,
                "billing_multiplier": 1.05,
            }
        },
    }
    assert estimate_cny("model", 1_000_000, 1_000_000, pricing) == 90.72


def test_estimate_cny_handles_native_cny() -> None:
    pricing = {
        "usd_to_cny_budget_rate": 7.2,
        "models": {
            "model": {
                "currency": "CNY",
                "input_per_million": 3.0,
                "output_per_million": 9.0,
                "billing_multiplier": 1.0,
            }
        },
    }
    assert estimate_cny("model", 1_000_000, 1_000_000, pricing) == 12.0
