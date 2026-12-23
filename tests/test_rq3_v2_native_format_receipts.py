from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts


def test_native_format_rejection_restores_the_billed_response(tmp_path: Path) -> None:
    context = AdapterContext("run", "task", "repo", "agent", "model", "local", 1)
    adapter = MiniSweAgentAdapter(context)
    text = "The response contains no executable action."
    usage = {"prompt_tokens": 17, "completion_tokens": 13}
    response = {"usage": usage, "choices": [{"message": {"content": text}}]}
    messages = [
        {"role": "system", "content": "One action"},
        {"role": "user", "content": "Task"},
        {"role": "user", "content": "Format feedback", "extra": {
            "interrupt_type": "FormatError", "model_response": text, "response": response,
        }},
        {"role": "exit", "content": "LimitsExceeded"},
    ]
    receipt = tmp_path / "server.jsonl"
    receipt.write_text(json.dumps({
        "input_tokens": 17, "output_tokens": 13,
        "choice_metrics": [{"content_sha256": hashlib.sha256(text.encode()).hexdigest()}],
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="response count"):
        verify_native_receipts(adapter.normalize_messages(messages), receipt, 1)

    events = adapter.normalize_messages(recover_format_rejections(messages))
    verify_native_receipts(events, receipt, 1)
    assert events[2].action is None
    assert events[3].event_type == "observation"
    assert sum(event.input_tokens or 0 for event in events) == 17
    assert messages[2]["extra"]["response"] is response
