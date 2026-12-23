from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AgentlessContextGuardExceeded(RuntimeError):
    """Raised before an oversized post-localization request is transmitted."""


def frozen_primary_prompt(config: dict[str, Any]) -> str:
    """Return the user prompt counted by the frozen cl100k_base method."""
    messages = config.get("messages") or []
    user_contents = [
        message.get("content", "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    if not user_contents:
        raise ValueError("Agentless request has no user prompt to screen")
    if any(not isinstance(content, str) for content in user_contents):
        raise ValueError("Agentless user prompt is not a frozen plain-text request")
    return "\n".join(user_contents)


class AgentlessStagedContextGuard:
    """Append-only Stage-1/downstream accounting and Amendment-04 enforcement."""

    def __init__(self, *, cap: int, log_path: Path, encoding: Any) -> None:
        self.cap = cap
        self.log_path = log_path
        self.encoding = encoding
        self.stage1_completed = False
        self.selected_files: tuple[str, ...] = ()
        self.request_index = 0
        self.accounting = {
            "localization_screen": {
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "runtime_seconds": 0.0,
            },
            "downstream": {
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "runtime_seconds": 0.0,
            },
            "replacement_screening": {
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "runtime_seconds": 0.0,
            },
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, payload: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def complete_stage1(self, selected_files: list[str]) -> None:
        self.stage1_completed = True
        self.selected_files = tuple(selected_files)
        self._append(
            {
                "event": "stage1_selection_locked",
                "captured_at_utc": datetime.now(UTC).isoformat(),
                "selected_files": list(self.selected_files),
                "selected_file_count": len(self.selected_files),
                "outcome_opened": False,
            }
        )

    def request(
        self,
        config: dict[str, Any],
        send: Callable[[dict[str, Any]], Any],
    ) -> Any:
        prompt = frozen_primary_prompt(config)
        tokens = len(self.encoding.encode(prompt))
        is_stage1 = self.request_index == 0
        request_index = self.request_index
        self.request_index += 1
        phase = "localization_screen" if is_stage1 else "downstream"
        if not is_stage1 and not self.stage1_completed:
            raise RuntimeError("Downstream Agentless request attempted before Stage 1 lock")
        allowed = is_stage1 or tokens <= self.cap
        decision = {
            "event": "request_guard_decision",
            "captured_at_utc": datetime.now(UTC).isoformat(),
            "request_index": request_index,
            "phase": phase,
            "input_tokens": tokens,
            "cap_tokens": self.cap,
            "predicate": "stage1_ordinary_or_downstream_input_tokens_lte_cap",
            "allowed": allowed,
            "selected_files": list(self.selected_files) if not is_stage1 else [],
            "outcome_opened": False,
        }
        self._append(decision)
        if not allowed:
            raise AgentlessContextGuardExceeded(
                f"post-localization request {request_index} has {tokens} tokens > {self.cap}"
            )

        started = time.perf_counter()
        try:
            response = send(config)
        except Exception as exc:
            self._append(
                decision
                | {
                    "event": "request_completed",
                    "completed_at_utc": datetime.now(UTC).isoformat(),
                    "runtime_seconds": time.perf_counter() - started,
                    "transmitted": True,
                    "error_type": type(exc).__name__,
                }
            )
            raise
        runtime = time.perf_counter() - started
        usage = getattr(response, "usage", None)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        bucket = self.accounting[phase]
        bucket["requests"] += 1
        bucket["input_tokens"] += tokens
        bucket["output_tokens"] += output_tokens
        bucket["runtime_seconds"] += runtime
        self._append(
            decision
            | {
                "event": "request_completed",
                "completed_at_utc": datetime.now(UTC).isoformat(),
                "runtime_seconds": runtime,
                "transmitted": True,
                "output_tokens": output_tokens,
            }
        )
        return response
