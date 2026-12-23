from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.run_rq5_siliconflow_compatibility_smoke import estimate_cost


def test_siliconflow_extension_is_separate_and_balanced() -> None:
    path = Path(
        "artifacts/protocol_amendments/"
        "rq5-api-cn-siliconflow-family-breadth-v1.json"
    )
    amendment = json.loads(path.read_text(encoding="utf-8"))
    assert amendment["original_api_main_membership"] is False
    assert amendment["original_912_cell_protocol_unchanged"] is True
    assert len(amendment["models"]) == 3
    assert amendment["design"]["planned_cells"] == 540
    assert amendment["design"]["task_count"] == 30
    assert len(amendment["design"]["agents"]) == 2
    assert len(amendment["design"]["conditions"]) == 3


def test_budget_guard_uses_uncached_cached_and_output_rates() -> None:
    pricing = yaml.safe_load(
        Path("configs/siliconflow_pricing_snapshot.yaml").read_text(encoding="utf-8")
    )
    cost = estimate_cost(
        "zai-org/GLM-5.3",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cached_tokens=250_000,
        pricing=pricing,
    )
    assert cost == 34.5


def test_llama_extension_is_post_confirmatory() -> None:
    path = Path(
        "artifacts/protocol_amendments/"
        "rq5-local-family-breadth-llama31-v1.json"
    )
    amendment = json.loads(path.read_text(encoding="utf-8"))
    assert amendment["confirmatory_matrix_membership"] is False
    assert amendment["historical_three_model_matrix_unchanged"] is True
    assert amendment["model"]["revision"] == (
        "0e9e39f249a16976918f6564b8830bc894c89659"
    )
    assert amendment["design"]["planned_cells"] == 180
