from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from tracecalib.instrumentation.schema import TraceEvent

UNCERTAINTY_KEYS = frozenset(
    {
        "mean_token_logprob",
        "mean_token_entropy",
        "self_consistency",
        "sample_disagreement",
        "verbal_confidence",
    }
)
TOKEN_UNCERTAINTY_KEYS = frozenset({"mean_token_logprob", "mean_token_entropy"})
CHECKPOINT_UNCERTAINTY_KEYS = frozenset(
    {
        "verbal_confidence",
        "mean_token_logprob",
        "mean_token_entropy",
        "self_consistency",
        "sample_disagreement",
    }
)


def instrumentation_sample_count(
    request_n: int, configured_samples: int, sample_uncertainty_requested: bool
) -> int:
    if request_n < 1 or configured_samples < 1:
        raise ValueError("Sample counts must be positive")
    return (
        request_n + max(0, configured_samples - 1)
        if sample_uncertainty_requested
        else request_n
    )


def sample_agreement(contents: list[str]) -> dict[str, float]:
    if len(contents) < 2:
        return {}
    pairs = [
        (left, right)
        for index, left in enumerate(contents)
        for right in contents[index + 1 :]
    ]
    exact = sum(left.strip() == right.strip() for left, right in pairs) / len(pairs)
    disagreements: list[float] = []
    for left, right in pairs:
        left_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]+", left.lower()))
        right_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]+", right.lower()))
        union = left_tokens | right_tokens
        similarity = len(left_tokens & right_tokens) / len(union) if union else 1.0
        disagreements.append(1.0 - similarity)
    return {
        "self_consistency": exact,
        "sample_disagreement": sum(disagreements) / len(disagreements),
    }


def _response_hash(reference: str | None) -> str | None:
    return reference.removeprefix("sha256:") if reference else None


def load_response_uncertainty(
    path: Path, captured_after: datetime | None = None
) -> dict[str, deque[dict[str, float]]]:
    measurements: dict[str, deque[dict[str, float]]] = defaultdict(deque)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        captured = row.get("captured_at_utc")
        if captured_after is not None and isinstance(captured, str):
            if datetime.fromisoformat(captured) < captured_after:
                continue
        for choice in row.get("choice_metrics") or []:
            content_hash = choice.get("content_sha256")
            if not content_hash:
                continue
            values = {
                key: float(choice[key])
                for key in UNCERTAINTY_KEYS
                if isinstance(choice.get(key), (int, float))
            }
            if values:
                measurements[str(content_hash)].append(values)
    return measurements


def request_log_usage(path: Path, captured_after: datetime | None = None) -> dict[str, int]:
    totals = {
        "primary_input_tokens": 0,
        "primary_output_tokens": 0,
        "instrumentation_input_tokens": 0,
        "instrumentation_output_tokens": 0,
        "requests": 0,
    }
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        captured = row.get("captured_at_utc")
        if captured_after is not None and isinstance(captured, str):
            if datetime.fromisoformat(captured) < captured_after:
                continue
        totals["requests"] += 1
        totals["primary_input_tokens"] += int(row.get("input_tokens") or 0)
        totals["primary_output_tokens"] += int(row.get("output_tokens") or 0)
        totals["instrumentation_input_tokens"] += int(
            row.get("instrumentation_input_tokens") or row.get("input_tokens") or 0
        )
        totals["instrumentation_output_tokens"] += int(
            row.get("instrumentation_output_tokens") or row.get("output_tokens") or 0
        )
    return totals


def attach_response_uncertainty(
    events: Iterable[TraceEvent], request_log: Path, captured_after: datetime | None = None
) -> tuple[list[TraceEvent], dict[str, int]]:
    queues = load_response_uncertainty(request_log, captured_after)
    attached: list[TraceEvent] = []
    response_events = 0
    enriched_events = 0
    for event in events:
        content_hash = _response_hash(event.model_response_ref)
        measurement = None
        if content_hash:
            response_events += 1
            queue = queues.get(content_hash)
            if queue:
                measurement = queue.popleft()
        if measurement:
            enriched_events += 1
            event = event.model_copy(update={"uncertainty": event.uncertainty | measurement})
        attached.append(event)
    return attached, {
        "response_events": response_events,
        "enriched_response_events": enriched_events,
        "missing_response_events": response_events - enriched_events,
    }


def validate_uncertainty_coverage(events: Iterable[TraceEvent]) -> dict[str, int]:
    """Validate the prespecified split between response and checkpoint metrics."""
    materialized = list(events)
    response_events = [
        event
        for event in materialized
        if event.model_response_ref and not event.metadata.get("measurement_only")
    ]
    probe_events = [
        event for event in materialized if event.event_type == "uncertainty_probe"
    ]
    missing_token_events = sum(
        not TOKEN_UNCERTAINTY_KEYS.issubset(event.uncertainty)
        for event in response_events
    )
    incomplete_probe_events = sum(
        not CHECKPOINT_UNCERTAINTY_KEYS.issubset(event.uncertainty)
        for event in probe_events
    )
    return {
        "genuine_response_events": len(response_events),
        "missing_token_metric_events": missing_token_events,
        "checkpoint_probe_events": len(probe_events),
        "incomplete_checkpoint_probe_events": incomplete_probe_events,
    }
