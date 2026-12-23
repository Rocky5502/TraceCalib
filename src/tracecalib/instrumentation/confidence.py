from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from tracecalib.features import CHECKPOINTS
from tracecalib.instrumentation.schema import Stage, TraceEvent

CONFIDENCE_MAX_TOKENS = 128


@dataclass(frozen=True, slots=True)
class ConfidenceProbeResult:
    checkpoint: float
    verbal_confidence: float
    input_tokens: int
    output_tokens: int
    response_sha256: str


def _prefix_summary(events: list[TraceEvent], checkpoint: float) -> str:
    prefix = [event for event in events if event.progress <= checkpoint]
    if not prefix:
        prefix = [events[0]]
    rows = [
        {
            "progress": round(event.progress, 4),
            "stage": event.stage.value,
            "event_type": event.event_type,
            "has_action": bool(event.action),
            "has_tool_error": bool(event.tool_error),
            "retrieval_reference_count": len(event.retrieval_refs),
            "input_tokens": event.input_tokens or 0,
            "output_tokens": event.output_tokens or 0,
        }
        for event in prefix
        if not event.metadata.get("measurement_only")
    ]
    return json.dumps(rows, separators=(",", ":"))


def confidence_prompt(
    problem_statement: str, events: list[TraceEvent], checkpoint: float
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Estimate whether the coding agent will ultimately produce a patch that passes "
                "the benchmark tests. Use only the supplied issue and trace prefix. Do not explain "
                "or show reasoning. The first character must be { and the last character must "
                "be }. "
                "Return exactly one JSON object: {\"confidence_success\": NUMBER}, where NUMBER is "
                "from 0 to 1."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Checkpoint: {checkpoint:.2f}\n"
                f"Issue:\n{problem_statement[:6000]}\n"
                f"Outcome-blind trace summary:\n{_prefix_summary(events, checkpoint)}"
            ),
        },
    ]


def parse_verbal_confidence(content: str) -> float:
    match = re.search(r'"confidence_success"\s*:\s*(-?(?:\d+(?:\.\d*)?|\.\d+))', content)
    if not match:
        raise ValueError("Confidence probe did not return confidence_success JSON")
    value = float(match.group(1))
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence_success must be in [0, 1]")
    return value


def run_confidence_probes(
    *,
    events: list[TraceEvent],
    problem_statement: str,
    base_url: str,
    model: str,
    seed: int,
    timeout_seconds: float = 180.0,
) -> tuple[list[TraceEvent], list[ConfidenceProbeResult]]:
    if not events:
        raise ValueError("Cannot probe an empty trace")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    results: list[ConfidenceProbeResult] = []
    probe_events: list[TraceEvent] = []
    with httpx.Client(timeout=timeout_seconds) as client:
        for index, checkpoint in enumerate(CHECKPOINTS):
            response = client.post(
                endpoint,
                json={
                    "model": model,
                    "messages": confidence_prompt(problem_statement, events, checkpoint),
                    "max_tokens": CONFIDENCE_MAX_TOKENS,
                    "temperature": 0,
                    "seed": seed + 10_000 + index,
                    # Sample-based uncertainty is measured at the four frozen,
                    # outcome-blind checkpoints. Ordinary agent requests still record
                    # token likelihood/entropy but are not multiplied threefold.
                    "tracecalib_sample_uncertainty": True,
                },
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            content = str(payload["choices"][0]["message"]["content"])
            usage = payload.get("usage") or {}
            result = ConfidenceProbeResult(
                checkpoint=checkpoint,
                verbal_confidence=parse_verbal_confidence(content),
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                response_sha256=hashlib.sha256(content.encode()).hexdigest(),
            )
            results.append(result)
            reference = events[0]
            probe_events.append(
                TraceEvent(
                    run_id=reference.run_id,
                    step_id=max(event.step_id for event in events) + index + 1,
                    timestamp_utc=datetime.now(UTC),
                    progress=checkpoint,
                    stage=Stage.OTHER,
                    event_type="uncertainty_probe",
                    agent_id=reference.agent_id,
                    model_id=reference.model_id,
                    provider=reference.provider,
                    task_id=reference.task_id,
                    repository=reference.repository,
                    seed=reference.seed,
                    model_response_ref=f"sha256:{result.response_sha256}",
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    uncertainty={"verbal_confidence": result.verbal_confidence},
                    metadata={
                        "measurement_only": True,
                        "probe_contract": "standardized_prefix_confidence_v1",
                        "sample_uncertainty_scope": "frozen_checkpoint_probe",
                    },
                )
            )
    return events + probe_events, results
