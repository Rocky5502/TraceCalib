import json

import httpx
import pytest

from scripts.rq5_cloudrouter_wire import (
    ORIGIN,
    ROUTES,
    WireContractError,
    decode_response,
    encode_request,
    wire_request,
)


@pytest.mark.parametrize("model", ROUTES)
def test_group_key_and_exact_endpoint(model):
    path, field = ROUTES[model]
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "next"},
    ]
    payload = encode_request(model, history, 0.4, 1024)
    keys = {entry[1]: entry[1] + "-fixture" for entry in ROUTES.values()}
    with httpx.Client() as client:
        request = wire_request(client, model, payload, keys)
    assert str(request.url) == ORIGIN + path
    assert request.headers["authorization"] == f"Bearer {keys[field]}"
    data = json.loads(request.content)
    assert data["temperature"] == 0.4 and data["stream"] is False
    if model == "deepseek-flash":
        assert data["system"] == "sys" and data["messages"] == history[1:]
        assert data["thinking"] == {"type": "disabled"}
        assert request.headers["anthropic-version"] == "2023-06-01"
    else:
        assert data["messages"] == history and "thinking" not in data
        assert "anthropic-version" not in request.headers


def messages_response():
    return {
        "id": "fixture", "model": "deepseek-flash", "stop_reason": "max_tokens",
        "content": [{"type": "text", "text": "Visible"}, {"type": "text", "text": " text"}],
        "usage": {
            "input_tokens": 5, "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 11, "output_tokens": 17,
        },
    }


def test_messages_keeps_identity_request_id_and_all_usage_dimensions():
    result = decode_response(messages_response(), "deepseek-flash", 1024)
    assert result["model"] == "deepseek-flash" and result["id"] == "fixture"
    assert result["choices"][0]["message"]["content"] == "Visible text"
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["usage"] == {
        "prompt_tokens": 23, "completion_tokens": 17, "total_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 11},
    }


@pytest.mark.parametrize("unsupported", ["thinking", "redacted_thinking", "tool_use"])
def test_messages_rejects_unsupported_blocks(unsupported):
    data = messages_response()
    data["content"].append({"type": unsupported})
    with pytest.raises(WireContractError):
        decode_response(data, "deepseek-flash", 1024)


def test_messages_rejects_substitute_model_and_missing_usage():
    data = messages_response()
    with pytest.raises(WireContractError):
        decode_response(data | {"model": "deepseek-v4-flash"}, "deepseek-flash", 1024)
    with pytest.raises(WireContractError):
        decode_response(data | {"usage": {}}, "deepseek-flash", 1024)
