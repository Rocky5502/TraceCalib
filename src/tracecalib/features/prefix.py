from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from tracecalib.instrumentation.schema import Stage, TraceEvent

CHECKPOINTS = (0.25, 0.50, 0.75, 1.00)
FORBIDDEN_ONLINE_KEYS = frozenset(
    {
        "resolved",
        "resolution_status",
        "final_label",
        "gold_patch",
        "gold_files",
        "gold_changed_files",
        "hidden_tests",
        "hidden_test_outcomes",
        "evaluation",
        "evaluation_path",
        "post_intervention_outcome",
    }
)


def read_trace(path: Path) -> list[TraceEvent]:
    return [
        TraceEvent.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _keys(value: object) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key).lower()
            yield from _keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _keys(child)


def assert_outcome_blind(events: Iterable[TraceEvent]) -> None:
    found: set[str] = set()
    for event in events:
        found.update(FORBIDDEN_ONLINE_KEYS.intersection(_keys(event.model_dump(mode="json"))))
    if found:
        raise ValueError("Trace contains forbidden online fields: " + ", ".join(sorted(found)))


def _repeat_rate(values: list[str]) -> float:
    if not values:
        return 0.0
    return 1.0 - (len(set(values)) / len(values))


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def extract_prefix_features(
    events: Iterable[TraceEvent], checkpoint: float
) -> dict[str, float]:
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"Checkpoint must be one of {CHECKPOINTS}")
    ordered = sorted(events, key=lambda event: (event.progress, event.step_id))
    if not ordered:
        raise ValueError("Cannot extract features from an empty trace")
    assert_outcome_blind(ordered)
    run_ids = {event.run_id for event in ordered}
    task_ids = {event.task_id for event in ordered}
    if len(run_ids) != 1 or len(task_ids) != 1:
        raise ValueError("A feature row must contain one run and one task")
    prefix = [event for event in ordered if event.progress <= checkpoint]
    behavior = [event for event in prefix if not event.metadata.get("measurement_only")]

    stages = [event.stage.value for event in behavior]
    stage_counts = Counter(stages)
    transitions = sum(left != right for left, right in zip(stages, stages[1:], strict=False))
    actions = [event.action for event in behavior if event.action]
    prompts = [event.prompt_hash for event in behavior if event.prompt_hash]
    responses = [event.model_response_ref for event in behavior if event.model_response_ref]
    observations = [event.observation_hash for event in behavior if event.observation_hash]
    retrieval_refs = {
        reference for event in behavior for reference in event.retrieval_refs if reference
    }
    input_tokens = float(sum(event.input_tokens or 0 for event in behavior))
    output_tokens = float(sum(event.output_tokens or 0 for event in behavior))
    n_events = float(len(behavior))
    model_events = sum(bool(event.model_response_ref) for event in behavior)
    tool_events = sum(bool(event.tool_name or event.action) for event in behavior)
    test_events = sum(
        bool(event.test_signature)
        or any(
            token in (event.action or "").lower()
            for token in ("pytest", "unittest", "tox", "nox", " test")
        )
        for event in behavior
    )

    features: dict[str, float] = {
        "checkpoint": checkpoint,
        "observed_progress": float(behavior[-1].progress) if behavior else 0.0,
        "event_count": n_events,
        "unique_stage_count": float(len(stage_counts)),
        "stage_transition_rate": _safe_ratio(float(transitions), n_events - 1.0),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "output_input_ratio": _safe_ratio(output_tokens, input_tokens),
        "model_event_fraction": _safe_ratio(float(model_events), n_events),
        "tool_event_fraction": _safe_ratio(float(tool_events), n_events),
        "tool_error_fraction": _safe_ratio(
            float(sum(bool(event.tool_error) for event in behavior)), n_events
        ),
        "test_event_fraction": _safe_ratio(float(test_events), n_events),
        "retrieval_reference_count": float(len(retrieval_refs)),
        "action_repeat_rate": _repeat_rate(actions),
        "prompt_repeat_rate": _repeat_rate(prompts),
        "response_repeat_rate": _repeat_rate(responses),
        "observation_repeat_rate": _repeat_rate(observations),
    }
    for stage in Stage:
        features[f"stage_fraction_{stage.value}"] = _safe_ratio(
            float(stage_counts[stage.value]), n_events
        )
    for key in sorted({key for event in prefix for key in event.uncertainty}):
        values = [event.uncertainty[key] for event in prefix if key in event.uncertainty]
        features[f"uncertainty_mean_{key}"] = sum(values) / len(values)
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError("Feature row contains a non-finite value")
    return features
