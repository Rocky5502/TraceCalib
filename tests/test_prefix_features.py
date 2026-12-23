from __future__ import annotations

import pytest

from tracecalib.features.prefix import extract_prefix_features
from tracecalib.instrumentation.schema import Stage, TraceEvent


def _event(step: int, progress: float, **kwargs) -> TraceEvent:
    return TraceEvent(
        run_id="run-1",
        step_id=step,
        progress=progress,
        stage=kwargs.pop("stage", Stage.RETRIEVAL),
        event_type=kwargs.pop("event_type", "assistant"),
        agent_id="agent",
        model_id="model",
        provider="local",
        task_id="task",
        **kwargs,
    )


def test_extract_prefix_features_never_reads_future_events() -> None:
    events = [
        _event(0, 0.25, input_tokens=100, model_response_ref="sha256:a"),
        _event(1, 0.50, input_tokens=200, model_response_ref="sha256:b"),
        _event(2, 1.00, input_tokens=900, tool_error="future failure"),
    ]

    features = extract_prefix_features(events, 0.50)

    assert features["event_count"] == 2
    assert features["input_tokens"] == 300
    assert features["tool_error_fraction"] == 0


def test_extract_prefix_features_does_not_borrow_first_future_event() -> None:
    future = _event(
        0,
        0.50,
        input_tokens=100,
        model_response_ref="sha256:future",
        tool_error="future failure",
    )

    features = extract_prefix_features([future], 0.25)

    assert features["observed_progress"] == 0
    assert features["event_count"] == 0
    assert features["input_tokens"] == 0
    assert features["tool_error_fraction"] == 0


def test_extract_prefix_features_computes_stage_and_repeat_signals() -> None:
    events = [
        _event(0, 0.25, action="rg parser", model_response_ref="sha256:a"),
        _event(1, 0.50, action="rg parser", model_response_ref="sha256:a"),
        _event(2, 0.75, stage=Stage.GENERATION, model_response_ref="sha256:b"),
        _event(3, 1.00, stage=Stage.EXECUTION, action="pytest -q"),
    ]

    features = extract_prefix_features(events, 1.00)

    assert features["action_repeat_rate"] == pytest.approx(1 / 3)
    assert features["response_repeat_rate"] == pytest.approx(1 / 3)
    assert features["stage_transition_rate"] == pytest.approx(2 / 3)
    assert features["test_event_fraction"] == pytest.approx(0.25)


def test_extract_prefix_features_rejects_forbidden_outcome_metadata() -> None:
    event = _event(0, 1.00, metadata={"resolved": True})

    with pytest.raises(ValueError, match="forbidden online fields"):
        extract_prefix_features([event], 1.00)


def test_measurement_events_add_uncertainty_without_changing_behavior_counts() -> None:
    behavior = _event(0, 0.25, input_tokens=100)
    probe = _event(
        1,
        0.25,
        stage=Stage.OTHER,
        event_type="uncertainty_probe",
        input_tokens=999,
        uncertainty={"verbal_confidence": 0.6},
        metadata={"measurement_only": True},
    )

    features = extract_prefix_features([behavior, probe], 0.25)

    assert features["event_count"] == 1
    assert features["input_tokens"] == 100
    assert features["uncertainty_mean_verbal_confidence"] == 0.6
