from __future__ import annotations

from typing import Any


def mistral_alternating_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], int]:
    """Adapt OpenAI-style histories to Mistral's strict alternating chat template.

    The optional leading system message is preserved. Tool/environment/exit messages are
    observations from the user's side. Adjacent messages assigned to the same side are joined
    rather than dropped or reordered.
    """
    alternating: list[dict[str, str]] = []
    changes = 0
    for index, message in enumerate(messages):
        source_role = str(message["role"])
        if source_role == "system" and index == 0:
            role = "system"
        elif source_role == "assistant":
            role = "assistant"
        else:
            role = "user"
        if role != source_role:
            changes += 1
        content = str(message["content"])
        if alternating and alternating[-1]["role"] == role:
            alternating[-1]["content"] += "\n\n" + content
            changes += 1
        else:
            alternating.append({"role": role, "content": content})
    return alternating, changes
