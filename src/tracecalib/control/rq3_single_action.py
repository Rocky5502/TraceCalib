"""The structured Mini-SWE action wire contract for the prospective RQ3 extension."""

from __future__ import annotations

import json

MAX_COMMAND_CHARS = 2048
DECODER_VERSION = "rq3-json-single-action-v1"
ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "minLength": 1, "maxLength": MAX_COMMAND_CHARS},
    },
    "required": ["command"],
    "additionalProperties": False,
}


def _one_command(pairs: list[tuple[str, object]]) -> dict[str, str]:
    if len(pairs) != 1 or pairs[0][0] != "command" or not isinstance(pairs[0][1], str):
        raise ValueError("Expected exactly one string-valued command")
    return {"command": pairs[0][1]}


def decode_action(content: str, finish_reason: str | None) -> str | None:
    """Return a byte-for-byte command from one complete JSON object."""
    if finish_reason != "stop" or not content.lstrip().startswith("{"):
        return None
    try:
        command = json.loads(content, object_pairs_hook=_one_command)["command"]
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(command, str) or not command.strip()
        or len(command) > MAX_COMMAND_CHARS or "```" in command
        or any(ord(char) < 32 or 0x7F <= ord(char) <= 0x9F or 0xD800 <= ord(char) <= 0xDFFF
               for char in command)
    ):
        return None
    return command


def recovery_wire_text(content: str, finish_reason: str | None) -> str:
    """Translate a complete structured reply into the frozen admission adapter's fence."""
    command = decode_action(content, finish_reason)
    if command is None or command != command.strip():
        return ""
    return f"```mswea_bash_command\n{command}\n```"
