from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from tracecalib.instrumentation.schema import Stage, TraceEvent
from tracecalib.instrumentation.uncertainty import (
    attach_response_uncertainty,
    instrumentation_sample_count,
    request_log_usage,
    sample_agreement,
    validate_uncertainty_coverage,
)


def _event(reference: str) -> TraceEvent:
    return TraceEvent(
        run_id="run-1",
        step_id=0,
        progress=1.0,
        stage=Stage.GENERATION,
        event_type="assistant",
        agent_id="agent",
        model_id="model",
        provider="local",
        task_id="task",
        model_response_ref=f"sha256:{reference}",
    )


def test_attach_response_uncertainty_filters_old_requests(tmp_path) -> None:
    started = datetime.now(UTC)
    old = (started - timedelta(minutes=1)).isoformat()
    current = (started + timedelta(seconds=1)).isoformat()
    path = tmp_path / "requests.jsonl"
    rows = [
        {
            "captured_at_utc": old,
            "choice_metrics": [{"content_sha256": "abc", "mean_token_entropy": 99}],
        },
        {
            "captured_at_utc": current,
            "input_tokens": 10,
            "output_tokens": 4,
            "instrumentation_input_tokens": 30,
            "instrumentation_output_tokens": 12,
            "choice_metrics": [
                {
                    "content_sha256": "abc",
                    "mean_token_entropy": 1.2,
                    "mean_token_logprob": -0.3,
                    "ignored": 7,
                }
            ],
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    events, summary = attach_response_uncertainty([_event("abc")], path, started)

    assert events[0].uncertainty == {
        "mean_token_entropy": 1.2,
        "mean_token_logprob": -0.3,
    }
    assert summary == {
        "response_events": 1,
        "enriched_response_events": 1,
        "missing_response_events": 0,
    }
    assert request_log_usage(path, started) == {
        "primary_input_tokens": 10,
        "primary_output_tokens": 4,
        "instrumentation_input_tokens": 30,
        "instrumentation_output_tokens": 12,
        "requests": 1,
    }


def test_sample_agreement_reports_exact_and_lexical_disagreement() -> None:
    values = sample_agreement(["edit parser file", "edit parser file", "run tests"])

    assert values["self_consistency"] == pytest.approx(1 / 3)
    assert 0 < values["sample_disagreement"] < 1


def test_trace_event_rejects_nonfinite_uncertainty() -> None:
    payload = _event("abc").model_dump()
    payload["uncertainty"] = {"mean_token_entropy": float("nan")}
    with pytest.raises(ValidationError, match="must be finite"):
        TraceEvent.model_validate(payload)


def test_uncertainty_coverage_separates_responses_from_checkpoint_probes() -> None:
    response = _event("response").model_copy(
        update={"uncertainty": {"mean_token_logprob": -0.2, "mean_token_entropy": 0.4}}
    )
    probe = _event("probe").model_copy(
        update={
            "event_type": "uncertainty_probe",
            "metadata": {"measurement_only": True},
            "uncertainty": {
                "verbal_confidence": 0.7,
                "mean_token_logprob": -0.1,
                "mean_token_entropy": 0.3,
                "self_consistency": 2 / 3,
                "sample_disagreement": 0.2,
            },
        }
    )

    assert validate_uncertainty_coverage([response, probe]) == {
        "genuine_response_events": 1,
        "missing_token_metric_events": 0,
        "checkpoint_probe_events": 1,
        "incomplete_checkpoint_probe_events": 0,
    }


def test_auxiliary_samples_are_limited_to_explicit_checkpoint_requests() -> None:
    assert instrumentation_sample_count(1, 3, False) == 1
    assert instrumentation_sample_count(1, 3, True) == 3
