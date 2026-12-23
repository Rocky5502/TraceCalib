import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from scripts.rq5_siliconflow_transport import ENDPOINT, SiliconFlowTransport, TransportStop

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/frozen/rq5_siliconflow_tranche01.json"
MESSAGES = [{"role": "user", "content": "Synthetic plumbing check"}]
KEY = "local-placeholder"


def glm_run(transport: SiliconFlowTransport) -> str:
    return next(run for run, model in transport.models.items() if model == "zai-org/GLM-5.3")


def response(prompt: int, completion: int, reasoning: int) -> dict:
    return {
        "model": "zai-org/GLM-5.3",
        "id": "fixture-request",
        "choices": [{"message": {"content": "fixture response"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


def test_keeps_request_shape_and_counts_reasoning(tmp_path: Path) -> None:
    ledger = tmp_path / "a.sqlite"

    def mock(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == ENDPOINT
        trace_id = request.headers["X-Trace-Id"]
        assert UUID(trace_id).version == 4
        assert json.loads(request.content) == {
            "model": "zai-org/GLM-5.3",
            "messages": MESSAGES,
            "temperature": 0,
            "max_tokens": 1024,
            "stream": False,
        }
        with closing(sqlite3.connect(ledger)) as db:
            assert db.execute(
                "SELECT status, reserved_micros, client_trace_id FROM attempts"
            ).fetchone() == (
                "reserved",
                29_360_128,
                trace_id,
            )
        return httpx.Response(
            200, headers={"x-siliconcloud-trace-id": trace_id}, json=response(200, 1210, 1200)
        )

    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        transport = SiliconFlowTransport(ROOT, MANIFEST, ledger, KEY, client)
        assert transport.complete(glm_run(transport), MESSAGES)["id"] == "fixture-request"
    with closing(sqlite3.connect(ledger)) as db:
        assert db.execute(
            """SELECT status, completion, reasoning, estimated_micros,
               returned_model, finish_reason, cached FROM attempts"""
        ).fetchone() == ("transport_ok", 1210, 1200, 35_480, "zai-org/GLM-5.3", "stop", None)
        assert db.execute(
            "SELECT client_trace_id = provider_trace_id FROM attempts"
        ).fetchone() == (1,)
    assert MESSAGES[0]["content"].encode() not in ledger.read_bytes()
    assert KEY.encode() not in ledger.read_bytes()


def test_reservations_stop_before_overspend_and_survive_reopen(tmp_path: Path) -> None:
    calls = 0

    def mock(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response(1, 1_048_575, 1_048_575))

    ledger = tmp_path / "a.sqlite"
    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        transport = SiliconFlowTransport(ROOT, MANIFEST, ledger, KEY, client)
        for _ in range(3):
            transport.complete(glm_run(transport), MESSAGES)
        resumed = SiliconFlowTransport(ROOT, MANIFEST, ledger, KEY, client)
        with pytest.raises(TransportStop, match="CNY 100"):
            resumed.complete(glm_run(resumed), MESSAGES)
    assert calls == 3


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (
            httpx.Response(302, headers={"location": "https://example.com/"}),
            "provider_http_failure",
        ),
        (httpx.Response(200, json={"usage": {}}), "provider_usage_invalid"),
        (
            httpx.Response(200, json=response(2, 3, 2) | {"model": "unexpected"}),
            "provider_model_mismatch",
        ),
    ],
)
def test_ambiguous_bill_and_identity_fail_closed(
    tmp_path: Path, reply: httpx.Response, status: str
) -> None:
    calls = 0

    def mock(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return reply

    ledger = tmp_path / "a.sqlite"
    with httpx.Client(transport=httpx.MockTransport(mock), follow_redirects=True) as client:
        transport = SiliconFlowTransport(ROOT, MANIFEST, ledger, KEY, client)
        with pytest.raises(TransportStop):
            transport.complete(glm_run(transport), MESSAGES)
        with pytest.raises(TransportStop, match="reconciliation"):
            transport.complete(glm_run(transport), MESSAGES)
    assert calls == 1
    with closing(sqlite3.connect(ledger)) as db:
        assert db.execute("SELECT status, estimated_micros FROM attempts").fetchone() == (
            status,
            None,
        )


def test_rejects_unlisted_run_and_credential_in_payload(tmp_path: Path) -> None:
    def mock(_: httpx.Request) -> httpx.Response:
        pytest.fail("Rejected requests must never reach the provider")

    with httpx.Client(transport=httpx.MockTransport(mock)) as client:
        transport = SiliconFlowTransport(ROOT, MANIFEST, tmp_path / "a.sqlite", KEY, client)
        with pytest.raises(TransportStop, match="absent"):
            transport.complete("unlisted", MESSAGES)
        with pytest.raises(TransportStop, match="secret-free"):
            transport.complete(glm_run(transport), [{"role": "user", "content": KEY}])


@pytest.mark.parametrize(
    ("failure", "error", "ledger_status"),
    [
        (KeyboardInterrupt, KeyboardInterrupt, "reserved"),
        (httpx.ReadTimeout, TransportStop, "transport_failure"),
    ],
)
def test_interruption_keeps_reservation_for_reconciliation(
    tmp_path: Path, failure: type[BaseException], error: type[BaseException], ledger_status: str
) -> None:
    def interrupted(request: httpx.Request) -> httpx.Response:
        if failure is httpx.ReadTimeout:
            raise httpx.ReadTimeout("fixture timeout", request=request)
        raise failure

    def forbidden(_: httpx.Request) -> httpx.Response:
        pytest.fail("An unresolved reservation must prevent a second request")

    ledger = tmp_path / "a.sqlite"
    with httpx.Client(transport=httpx.MockTransport(interrupted)) as client:
        transport = SiliconFlowTransport(ROOT, MANIFEST, ledger, KEY, client)
        with pytest.raises(error):
            transport.complete(glm_run(transport), MESSAGES)
    with closing(sqlite3.connect(ledger)) as db:
        status, trace_id, provider_trace_id = db.execute(
            "SELECT status, client_trace_id, provider_trace_id FROM attempts"
        ).fetchone()
        assert status == ledger_status
        assert UUID(trace_id).version == 4
        assert provider_trace_id is None
    with httpx.Client(transport=httpx.MockTransport(forbidden)) as client:
        resumed = SiliconFlowTransport(ROOT, MANIFEST, ledger, KEY, client)
        with pytest.raises(TransportStop, match="reconciliation"):
            resumed.complete(glm_run(resumed), MESSAGES)
