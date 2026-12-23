"""Recover native Mini-SWE responses rejected by the format parser for RQ3 V2."""

from __future__ import annotations

import json
from pathlib import Path

from tracecalib.instrumentation.schema import TraceEvent


def recover_format_rejections(messages: list[dict]) -> list[dict]:
    """Keep the rejected provider response before the original format feedback."""
    measured = []
    for message in messages:
        extra = message.get("extra") or {}
        if message["role"] != "user" or extra.get("interrupt_type") != "FormatError":
            measured.append(message)
            continue
        response = extra["response"]
        choices = response["choices"]
        text = extra["model_response"]
        if (
            len(choices) != 1 or not isinstance(text, str) or not text
            or choices[0]["message"]["content"] != text
        ):
            raise ValueError("Native rejected response differs from the provider payload")
        measured.append({"role": "assistant", "content": text, "extra": {"response": response}})
        feedback = {key: value for key, value in extra.items() if key != "response"}
        measured.append({**message, "extra": feedback})
    return measured


def verify_native_receipts(events: list[TraceEvent], log: Path, requests: int) -> None:
    """Require one ordered, hash- and token-matched event for each baseline call."""
    baseline = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
    baseline = baseline[:requests]
    responses = [event for event in events if event.event_type == "assistant"]
    if not 0 < requests == len(responses) == len(baseline):
        raise ValueError("Native response count differs from server request receipts")
    for event, row in zip(responses, baseline, strict=True):
        metrics = row.get("choice_metrics") or []
        if (
            len(metrics) != 1
            or event.model_response_ref != f"sha256:{metrics[0].get('content_sha256')}"
            or event.input_tokens != row["input_tokens"]
            or event.output_tokens != row["output_tokens"]
        ):
            raise ValueError("Native response hash or token counts differ from its receipt")
