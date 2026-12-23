from __future__ import annotations

import importlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import httpx
import pytest

from scripts.derive_rq5_siliconflow_runners import AGENTLESS, CORE, MINI, derive
from scripts.rq5_siliconflow_agent_wiring import (
    MANIFEST,
    AgentTransport,
    guarded_response,
    validate_cell,
)
from scripts.rq5_siliconflow_transport import SiliconFlowTransport, TransportStop

REPO = Path(__file__).resolve().parents[1]
MODEL = "deepseek-ai/DeepSeek-V4-Flash"
MESSAGES = [{"role": "user", "content": "Synthetic adapter plumbing"}]


def cell_for(agent: str) -> dict:
    cells = json.loads((REPO / MANIFEST).read_bytes())["cells"]
    return next(cell for cell in cells if cell["agent"] == agent and cell["model_id"] == MODEL)


def fixture_reply(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    assert payload == {
        "model": MODEL,
        "messages": MESSAGES,
        "temperature": 0.0,
        "stream": False,
        "max_tokens": 1024,
    }
    return httpx.Response(
        200,
        json={
            "id": "mocked-request",
            "model": MODEL,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": '{"confidence_success": 0.75}'},
                    "finish_reason": "stop",
                },
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        },
    )


def test_derivation_retains_public_projection_and_context_guard(tmp_path: Path) -> None:
    outputs = derive(REPO, tmp_path)
    assert set(outputs) == {MINI, AGENTLESS, CORE}
    mini = (tmp_path / MINI).read_text()
    agentless = (tmp_path / AGENTLESS).read_text()
    core = (tmp_path / CORE).read_text()
    assert "litellm.completion(" not in mini
    assert ".post(" not in mini + agentless
    assert 'request["max_tokens"] = self.server.primary_max_tokens' in agentless
    assert 'if request.get("model") != self.server.exact_model:' in agentless
    assert "4096 if self.server.family" not in agentless
    assert 'degradation = retrieval_parameters(condition_metadata, "mini_swe_agent")' in mini
    assert '"step_limit": effective_step_limit,' in mini
    assert "AgentlessStagedContextGuard" in core
    assert (
        'allowed = ["instance_id", "problem_statement", "repo", "base_commit", "version"]' in (mini)
        and "columns=allowed" in core
    )
    with pytest.raises(FileExistsError):
        derive(REPO, tmp_path)


def test_cell_requires_exact_agent_task_condition_and_model() -> None:
    manifest = json.loads((REPO / MANIFEST).read_bytes())
    cell = cell_for("agentless")
    args = (cell["run_id"], cell["instance_id"], cell["condition"], "agentless", MODEL)
    validate_cell(manifest, *args)
    with pytest.raises(TransportStop, match="frozen"):
        validate_cell(manifest, *args[:3], "mini_swe_agent", MODEL)


def test_bridge_rejects_model_and_settings_changes(tmp_path: Path) -> None:
    log = tmp_path / "budget.sqlite"
    with httpx.Client(transport=httpx.MockTransport(fixture_reply)) as client:
        guard = SiliconFlowTransport(REPO, REPO / MANIFEST, log, "fixture-placeholder", client)
        binding = AgentTransport(guard, cell_for("agentless")["run_id"], MODEL)
        packet = {
            "model": MODEL,
            "messages": MESSAGES,
            "temperature": 0,
            "max_tokens": 1024,
            "stream": False,
        }
        assert guarded_response(binding, packet | {"model": "other"}).status_code == 422
        assert guarded_response(binding, packet | {"max_tokens": 4096}).status_code == 422
        assert guarded_response(binding, packet | {"thinking_budget": 128}).status_code == 422
        assert guarded_response(binding, packet).status_code == 200
    with closing(sqlite3.connect(log)) as db:
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone() == (1,)


def test_actual_agent_callers_use_shared_guard(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("litellm")
    pytest.importorskip("minisweagent")
    derive(REPO, tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    mini = importlib.import_module(Path(MINI).stem)
    agentless = importlib.import_module(Path(AGENTLESS).stem)
    log = tmp_path / "budget.sqlite"
    with httpx.Client(transport=httpx.MockTransport(fixture_reply)) as client:
        guard = SiliconFlowTransport(REPO, REPO / MANIFEST, log, "fixture-placeholder", client)
        calls = []
        ledger = SimpleNamespace(
            guard=lambda *_: None,
            append=lambda **entry: calls.append(entry),
            siliconflow=AgentTransport(guard, cell_for("mini_swe_agent")["run_id"], MODEL),
            call_index=1,
        )
        model = SimpleNamespace(
            physical_attempt=0,
            audit_ledger=ledger,
            exact_model_id=MODEL,
            accepted_model_ids={MODEL},
            config=SimpleNamespace(model_kwargs={"max_tokens": 1024}),
        )
        assert mini.AuditedGatewayModel._query(model, MESSAGES).model == MODEL
        assert (
            mini._run_probe(
                base_url="http://127.0.0.1",
                key="fixture-placeholder",
                model=MODEL,
                messages=MESSAGES,
                ledger=ledger,
                private_path=tmp_path / "probe.json",
            )[0]
            == 0.75
        )
        ledger.siliconflow = AgentTransport(guard, cell_for("agentless")["run_id"], MODEL)
        with agentless._Proxy(("127.0.0.1", 0), agentless._Handler) as proxy:
            proxy.ledger = ledger
            proxy.exact_model = MODEL
            proxy.accepted_model_ids = {MODEL}
            proxy.private_dir = tmp_path
            proxy.primary_max_tokens = 1024
            worker = Thread(target=proxy.serve_forever, daemon=True)
            worker.start()
            try:
                url = f"http://127.0.0.1:{proxy.server_port}/v1/chat/completions"
                assert (
                    httpx.post(url, json={"model": MODEL, "messages": MESSAGES}).status_code == 200
                )
                assert (
                    httpx.post(url, json={"model": "other", "messages": MESSAGES}).status_code
                    == 400
                )
            finally:
                proxy.shutdown()
                worker.join()
    assert len(calls) == 3
    with closing(sqlite3.connect(log)) as db:
        assert db.execute("SELECT status FROM attempts ORDER BY id").fetchall() == [
            ("transport_ok",),
            ("transport_ok",),
            ("transport_ok",),
        ]
