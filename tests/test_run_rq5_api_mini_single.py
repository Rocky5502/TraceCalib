from __future__ import annotations

import pytest

pytest.importorskip("litellm")

from scripts.run_rq5_api_mini_single import _estimate_cny


def test_agent_cost_estimate_matches_native_cny_contract() -> None:
    pricing = {
        "usd_to_cny_budget_rate": 7.2,
        "models": {
            "m": {
                "currency": "CNY",
                "input_per_million": 3.0,
                "output_per_million": 9.0,
                "billing_multiplier": 1.0,
            }
        },
    }
    assert _estimate_cny("m", 1_000_000, 1_000_000, pricing) == 12.0
