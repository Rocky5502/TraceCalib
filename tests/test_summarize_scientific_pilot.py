from __future__ import annotations

from scripts.summarize_scientific_pilot import feature_row


def test_feature_row_preserves_stage_and_repeat_accounting() -> None:
    events = [
        {"stage": "retrieval", "action": "search", "uncertainty": {}},
        {"stage": "retrieval", "action": "search", "uncertainty": {"risk": 0.4}},
        {"stage": "generation", "action": "edit", "tool_error": "failed"},
    ]
    result = feature_row("run", {"input_tokens": 10, "output_tokens": 2}, events)
    assert result["event_count"] == 3
    assert result["stage_coverage_count"] == 2
    assert result["stage_transition_count"] == 1
    assert result["repeated_action_count"] == 1
    assert result["consecutive_repeated_action_count"] == 1
    assert result["tool_error_count"] == 1
    assert result["uncertainty_value_count"] == 1
