from __future__ import annotations

import pytest

from tracecalib.instrumentation.confidence import (
    CONFIDENCE_MAX_TOKENS,
    confidence_prompt,
    parse_verbal_confidence,
)
from tracecalib.instrumentation.schema import Stage, TraceEvent


def _event(**kwargs) -> TraceEvent:
    return TraceEvent(
        run_id="run-1",
        step_id=0,
        progress=0.25,
        stage=Stage.RETRIEVAL,
        event_type="assistant",
        agent_id="agent",
        model_id="model",
        provider="local",
        task_id="task",
        action="rg secret implementation details",
        **kwargs,
    )


def test_parse_verbal_confidence_accepts_only_bounded_json_value() -> None:
    assert parse_verbal_confidence('{"confidence_success": 0.72}') == 0.72
    with pytest.raises(ValueError, match="did not return"):
        parse_verbal_confidence("probably 0.7")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        parse_verbal_confidence('{"confidence_success": 1.2}')


def test_confidence_prompt_uses_outcome_blind_structural_summary() -> None:
    prompt = confidence_prompt("Fix parser", [_event()], 0.25)
    content = prompt[-1]["content"]

    assert "Fix parser" in content
    assert "rg secret implementation details" not in content
    assert "has_action" in content
    assert "resolved" not in content
    assert "Do not explain or show reasoning" in prompt[0]["content"]
    assert CONFIDENCE_MAX_TOKENS == 128
