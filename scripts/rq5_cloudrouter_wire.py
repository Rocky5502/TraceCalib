"""Text-only wire adapter for the four approved prospective CloudRouter routes."""

from __future__ import annotations

from typing import Any

import httpx

ORIGIN = "https://console.cloudrouter.online"
ROUTES = {
    "gpt-5.6-terra": ("/v1/chat/completions", "OPENAI_API_KEY"),
    "claude-sonnet-4-6": ("/v1/chat/completions", "ANTHROPIC_API_KEY"),
    "deepseek-flash": ("/v1/messages", "DEEPSEEK_API_KEY"),
    "gemini-3.8-flash": ("/v1/chat/completions", "GEMINI_API_KEY"),
}


class WireContractError(ValueError):
    """A route request or response cannot be admitted to the experiment."""


def encode_request(
    model: str, messages: list[dict[str, Any]], temperature: float, max_tokens: int,
) -> dict[str, Any]:
    if model not in ROUTES or temperature not in (0.0, 0.4) or max_tokens not in (1024, 4096):
        raise WireContractError("Unknown model or sampling settings")
    if max_tokens == 4096 and model != "deepseek-flash":
        raise WireContractError("The larger probe cap is reserved for DeepSeek")
    if not messages or any(
        message.get("role") not in ("system", "user", "assistant")
        or not isinstance(message.get("content"), str)
        for message in messages
    ):
        raise WireContractError("Expected a text-only agent history")
    history = [{"role": m["role"], "content": m["content"]} for m in messages]
    payload = {
        "model": model, "messages": history, "temperature": temperature,
        "max_tokens": max_tokens, "stream": False,
    }
    if ROUTES[model][0] == "/v1/messages":
        if history[0]["role"] == "system":
            payload["system"] = history.pop(0)["content"]
        if not history or any(message["role"] == "system" for message in history):
            raise WireContractError("Messages accepts only a leading system entry")
        payload["thinking"] = {"type": "disabled"}
    return payload


def _tokens(usage: dict[str, Any], key: str, default: int | None = None) -> int:
    value = usage.get(key, default)
    if type(value) is not int or value < 0:
        raise WireContractError(f"Missing or invalid {key}")
    return value


def decode_response(data: dict[str, Any], model: str, max_tokens: int) -> dict[str, Any]:
    if data.get("model") != model:
        raise WireContractError("Returned model differs from the exact requested model")
    request_id, usage = data.get("id"), data.get("usage")
    if not isinstance(request_id, str) or not request_id or not isinstance(usage, dict):
        raise WireContractError("Missing provider request identity or usage")
    if ROUTES[model][0] == "/v1/messages":
        blocks = data.get("content")
        if not isinstance(blocks, list) or not blocks or any(
            not isinstance(block, dict) or block.get("type") != "text"
            or not isinstance(block.get("text"), str) for block in blocks
        ):
            raise WireContractError("Non-thinking DeepSeek must return only text blocks")
        content = "".join(block["text"] for block in blocks)
        finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}.get(
            data.get("stop_reason")
        )
        cached = _tokens(usage, "cache_read_input_tokens", 0)
        cache_write = _tokens(usage, "cache_creation_input_tokens", 0)
        input_tokens = _tokens(usage, "input_tokens") + cached + cache_write
        output_tokens = _tokens(usage, "output_tokens")
    else:
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise WireContractError("Expected one chat completion")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise WireContractError("Expected an assistant message")
        content, finish = message.get("content"), choice.get("finish_reason")
        details = usage.get("prompt_tokens_details") or {}
        if not isinstance(details, dict):
            raise WireContractError("Invalid prompt token details")
        cached = _tokens(details, "cached_tokens", 0)
        cache_write = _tokens(details, "cache_write_tokens", 0)
        input_tokens = _tokens(usage, "prompt_tokens")
        output_tokens = _tokens(usage, "completion_tokens")
    if not isinstance(content, str) or finish not in ("stop", "length", "content_filter"):
        raise WireContractError("Unsupported completion content or finish reason")
    if cached + cache_write > input_tokens or output_tokens > max_tokens:
        raise WireContractError("Usage falls outside the request contract")
    return {
        "id": request_id, "model": model, "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": finish}],
        "usage": {
            "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": cache_write},
        },
    }


def wire_request(
    client: httpx.Client, model: str, payload: dict[str, Any], credentials: dict[str, str],
) -> httpx.Request:
    """Build but do not send a request. The caller must reserve cost before sending."""
    path, field = ROUTES[model]
    if payload.get("model") != model or not credentials.get(field):
        raise WireContractError("Missing exact route credential or request identity")
    headers = {"Authorization": f"Bearer {credentials[field]}"}
    if path == "/v1/messages":
        headers["anthropic-version"] = "2023-06-01"
    return client.build_request("POST", ORIGIN + path, json=payload, headers=headers)
