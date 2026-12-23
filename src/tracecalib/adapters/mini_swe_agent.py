from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from tracecalib.instrumentation.redaction import sha256_text
from tracecalib.instrumentation.schema import Stage, TraceEvent

from .base import TraceAdapter


class MiniSweAgentAdapter(TraceAdapter):
    """Normalize mini-SWE-agent messages, commands, observations, and edits."""

    def normalize_messages(self, messages: list[Mapping[str, Any]]) -> list[TraceEvent]:
        native: list[dict[str, Any]] = []
        preceding_action: str | None = None
        for index, message in enumerate(messages):
            extra = message.get("extra", {})
            extra = extra if isinstance(extra, Mapping) else {}
            response = extra.get("response", {})
            response = response if isinstance(response, Mapping) else {}
            usage = response.get("usage", {})
            usage = usage if isinstance(usage, Mapping) else {}
            actions = extra.get("actions", [])
            actions = actions if isinstance(actions, list) else []
            action = (
                actions[0].get("command")
                if actions and isinstance(actions[0], Mapping)
                else None
            )
            role = str(message.get("role", "unknown"))
            kind = "observation" if role == "user" and index > 1 else role
            content = str(message.get("content", ""))
            native.append(
                {
                    "type": kind,
                    "content": content,
                    "action": action,
                    "preceding_action": preceding_action if kind == "observation" else None,
                    "tool": "bash" if action else None,
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                    "error": extra.get("exception_str"),
                    "content_sha256": sha256_text(content),
                }
            )
            if action:
                preceding_action = str(action)
        return self.normalize(native)

    def normalize_event(
        self, event: Mapping[str, Any], index: int, total: int
    ) -> TraceEvent:
        kind = str(event.get("type") or event.get("event_type") or "unknown").lower()
        text = str(
            event.get("content")
            or event.get("message")
            or event.get("command")
            or event.get("action")
            or ""
        )
        stage = self._stage(
            kind,
            " ".join(
                value
                for value in (
                    text,
                    str(event.get("action") or ""),
                    str(event.get("preceding_action") or ""),
                )
                if value
            ),
        )
        return TraceEvent(
            **self.common_fields(index, total),
            stage=stage,
            event_type=kind,
            tool_name=_optional(event.get("tool") or event.get("tool_name")),
            action=_optional(event.get("action") or event.get("command")),
            input_tokens=_integer(event.get("input_tokens")),
            output_tokens=_integer(event.get("output_tokens")),
            latency_ms=_number(event.get("latency_ms")),
            tool_error=_optional(event.get("error")),
            test_signature=_optional(event.get("test_signature")),
            observation_hash=(
                _optional(event.get("content_sha256")) if kind == "observation" else None
            ),
            model_response_ref=(
                f"sha256:{event['content_sha256']}"
                if kind == "assistant" and event.get("content_sha256")
                else None
            ),
            metadata={"native_index": index, "native_type": kind},
        )

    @staticmethod
    def _stage(kind: str, text: str) -> Stage:
        value = f"{kind} {text}".lower()
        if any(token in value for token in ("repair", "retry", "revert", "fix failure")):
            return Stage.REPAIR
        if any(token in value for token in ("edit", "patch", "write_file", "replace")):
            return Stage.GENERATION
        if any(token in value for token in ("plan", "todo")):
            return Stage.PLANNING
        if any(
            token in value for token in ("search", "grep", "rg ", "find", "read_file", "glob")
        ):
            return Stage.RETRIEVAL
        if re.search(r"\b(pytest|unittest|tox|nox|lint|execute|tests?)\b", value):
            return Stage.EXECUTION
        if kind in {"task", "issue", "system", "user"}:
            return Stage.SPECIFICATION
        return Stage.OTHER


def _optional(value: object) -> str | None:
    return str(value) if value not in (None, "") else None


def _integer(value: object) -> int | None:
    return int(value) if isinstance(value, (int, float)) else None


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None
