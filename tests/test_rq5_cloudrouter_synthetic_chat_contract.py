import httpx

from scripts.run_rq5_cloudrouter_synthetic_chat_contract import execute, response_fields


def test_exact_identity_parser_and_credible_usage_are_required():
    body = {
        "model": "gemini-3.8-flash",
        "choices": [{
            "message": {"content": '{"action":"use a+b","confidence":{"25":0.2,'
                                   '"50":0.4,"75":0.6,"100":0.8}}'},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 21, "completion_tokens": 25},
    }
    accepted = {"gemini-3.8-flash"}
    assert response_fields(httpx.Response(200, json=body), accepted)["status"] == "PASS"
    wrong_model = body | {"model": "gemini-3.8-flash-preview"}
    assert response_fields(httpx.Response(200, json=wrong_model), accepted)["status"] == "FAIL"
    missing_usage = body | {"usage": {}}
    receipt = response_fields(httpx.Response(200, json=missing_usage), accepted)
    assert receipt["status"] == "FAIL"
    assert receipt["output_tokens"] is None


def test_group_failure_preserves_attempt_skips_second_shape_and_checks_other_family(tmp_path):
    plan = {"chat_endpoint": "https://console.cloudrouter.online/v1/chat/completions", "requests": [
        {
            "family": family, "shape": shape, "key_field": family,
            "request": {"model": model}, "accepted_returned_model_ids": [model],
        }
        for family, shape, model in (
            ("google", "mini_swe_agent", "gemini-3.8-flash"),
            ("google", "agentless", "gemini-3.8-flash"),
            ("openai", "mini_swe_agent", "gpt-5.6-terra"),
        )
    ]}
    sent = []

    def reject(request):
        sent.append(request.headers["Authorization"])
        return httpx.Response(403, json={"error": {"code": "insufficient_balance"}})

    with httpx.Client(transport=httpx.MockTransport(reject)) as client:
        keys = {"google": "google-fixture", "openai": "openai-fixture"}
        rows = execute(plan, keys, tmp_path, client)
    assert sent == ["Bearer google-fixture", "Bearer openai-fixture"]
    assert [row["status"] for row in rows] == ["FAIL", "SKIPPED_AFTER_GROUP_FAILURE", "FAIL"]
    assert rows[0]["actual_cost_cny"] is None
    assert not (tmp_path / "google-agentless.claim.json").exists()


def test_messages_wire_keeps_thinking_evidence_separate_from_visible_json():
    body = {
        "model": "deepseek-flash",
        "content": [
            {"type": "redacted_thinking", "data": "fixture"},
            {"type": "text",
             "text": '{"action":"use a+b","confidence":{"25":0,"50":0.5,"75":0.5,"100":1}}'},
        ],
        "usage": {"input_tokens": 30, "output_tokens": 90, "cache_read_input_tokens": 4},
        "stop_reason": "end_turn",
    }
    row = response_fields(
        httpx.Response(200, json=body), {"deepseek-flash"}, protocol="messages"
    )
    assert row["status"] == "PASS"
    assert row["separate_reasoning_content_present"] is True
    assert row["cached_tokens"] == 4
