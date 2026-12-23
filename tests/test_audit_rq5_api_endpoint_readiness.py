from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_rq5_api_endpoint_readiness.py"
SPEC = importlib.util.spec_from_file_location("audit_rq5_api_endpoint_readiness", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_non_inference_endpoint_audit_records_no_secret_or_billable_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": model} for model in MODULE.EXPECTED_MODELS]},
            )
        if request.method == "OPTIONS":
            return httpx.Response(204)
        return httpx.Response(401, json={"error": "missing credential"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = MODULE.audit("https://example.test/v1", "private-test-value", client)
    serialized = json.dumps(result)
    assert all(result["expected_models_present"].values())
    assert result["inference_requests"] == 0
    assert result["billable_calls"] == 0
    assert "private-test-value" not in serialized
    assert result["ready_for_study_retry"] is False


def test_cloudrouter_catalog_checks_exact_ids_with_one_get() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        assert request.headers["Authorization"] == "Bearer private-test-value"
        return httpx.Response(200, json={"data": [
            {"id": "claude-sonnet-5"},
            {"id": "deepseek-v4-flash"},
        ]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = MODULE.audit_cloudrouter_catalog(
            "https://gateway.cloudrouter.online/v1/", "private-test-value", client
        )
    assert calls == [("GET", "https://gateway.cloudrouter.online/v1/models")]
    assert result["expected_models_present"]["claude-sonnet-5"] is True
    assert result["expected_models_present"]["deepseek-flash"] is False
    assert result["ready_for_study_retry"] is False
    assert result["inference_requests"] == 0
    assert "private-test-value" not in json.dumps(result)


def test_cloudrouter_console_origin_also_serves_model_catalog() -> None:
    assert MODULE.cloudrouter_catalog_url("https://console.cloudrouter.online") == (
        "https://console.cloudrouter.online/v1/models"
    )


@pytest.mark.parametrize("base_url", [
    "https://console.cloudrouter.online/dashboard",
    "https://cloudrouter.online.example.test",
    "http://gateway.cloudrouter.online",
])
def test_cloudrouter_rejects_wrong_base_before_sending_credentials(base_url: str) -> None:
    def unexpected_request(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid base received a request")

    with httpx.Client(transport=httpx.MockTransport(unexpected_request)) as client:
        with pytest.raises(ValueError, match="HTTPS API base"):
            MODULE.audit_cloudrouter_catalog(base_url, "private-test-value", client)


def test_cloudrouter_does_not_follow_redirects_with_credentials() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "gateway.cloudrouter.online"
        return httpx.Response(302, headers={"Location": "https://redirect.example.test"})

    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        result = MODULE.audit_cloudrouter_catalog(
            "https://gateway.cloudrouter.online", "private-test-value", client
        )
    assert result["models_status"] == 302
    assert not any(result["expected_models_present"].values())


def test_cloudrouter_four_group_keys_use_only_the_router_catalog() -> None:
    models = dict(zip(
        MODULE.CLOUDROUTER_GROUP_KEY_FIELDS, MODULE.EXPECTED_MODELS, strict=True
    ))
    env = {
        field: f"private-fixture-{family}"
        for family, field in MODULE.CLOUDROUTER_GROUP_KEY_FIELDS.items()
    }
    called = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "https://console.cloudrouter.online/v1/models"
        family = request.headers["Authorization"].removeprefix("Bearer private-fixture-")
        called.append(family)
        model = models[family] if family != "google" else "gemini-3.8-flash"
        return httpx.Response(200, json={"data": [{"id": model}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = MODULE.audit_cloudrouter_groups(
            "https://console.cloudrouter.online", env, client, models
        )
    assert called == list(models)
    for family, model in models.items():
        group = result["groups"][family]
        assert group["models_status"] == 200
        assert group["expected_models_present"][model] == (family != "google")
    assert result["billable_calls"] == 0
    assert "private-fixture-" not in json.dumps(result)
