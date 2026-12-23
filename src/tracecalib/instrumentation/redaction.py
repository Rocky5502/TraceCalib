from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable

SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "GEMINI_API_KEY",
    "SILICONFLOW_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)

TOKEN_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def environment_secret_values() -> tuple[str, ...]:
    return tuple(value for name in SECRET_ENV_NAMES if (value := os.getenv(name)))


def redact_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    redacted = text
    for value in (*environment_secret_values(), *tuple(extra_secrets)):
        if value:
            redacted = redacted.replace(value, "[REDACTED_SECRET]")
    for pattern in TOKEN_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted
