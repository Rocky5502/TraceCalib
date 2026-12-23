"""Connect the frozen mini-SWE-agent and Agentless request paths to SiliconFlow."""

from __future__ import annotations

import atexit
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes
from scripts.rq5_siliconflow_transport import ENDPOINT, SiliconFlowTransport, TransportStop
from scripts.run_rq5_siliconflow_compatibility_smoke import load_env

MANIFEST = Path("artifacts/frozen/rq5_siliconflow_tranche01.json")
STATE = Path("artifacts/private/rq5_siliconflow_tranche01")


@dataclass(frozen=True)
class AgentTransport:
    transport: SiliconFlowTransport
    run_id: str
    model: str

    def complete(self, messages: list[dict[str, str]], model: str) -> dict[str, Any]:
        if model != self.model:
            raise TransportStop("Agent requested a model outside its frozen cell")
        return self.transport.complete(self.run_id, messages)


def validate_cell(
    manifest: dict[str, Any],
    run_id: str,
    task_id: str,
    condition: str,
    agent: str,
    model: str,
) -> None:
    rows = [row for row in manifest["cells"] if row["run_id"] == run_id]
    expected = (task_id, condition, agent, model)
    if (
        len(rows) != 1
        or tuple(rows[0][field] for field in ("instance_id", "condition", "agent", "model_id"))
        != expected
    ):
        raise TransportStop("Agent arguments differ from the frozen SiliconFlow cell")


def bind_transport(
    contract: dict[str, Any],
    run_id: str,
    task_id: str,
    condition: str,
    agent: str,
    model: str,
) -> AgentTransport:
    repo = Path.cwd()
    raw, digest = checked_bytes(repo / MANIFEST)
    if contract.get("siliconflow_tranche_sha256") != digest:
        raise TransportStop("Execution contract lacks the frozen SiliconFlow manifest hash")
    validate_cell(json.loads(raw), run_id, task_id, condition, agent, model)
    key = os.getenv("SILICONFLOW_API_KEY")
    if not key and (repo / ".env.local").is_file():
        key = load_env(repo / ".env.local").get("SILICONFLOW_API_KEY")
    if not key:
        raise TransportStop("SiliconFlow credential is unavailable")
    state = repo / STATE
    state.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(trust_env=False, follow_redirects=False)
    try:
        transport = SiliconFlowTransport(
            repo, repo / MANIFEST, state / "budget.sqlite", key, client
        )
    except Exception:
        client.close()
        raise
    atexit.register(client.close)
    return AgentTransport(transport, run_id, model)


def guarded_response(binding: AgentTransport, payload: dict[str, Any]) -> httpx.Response:
    """Keep the reviewed HTTP-style adapters while delegating all external calls."""
    record = httpx.Request("POST", ENDPOINT)
    try:
        if (
            payload["max_tokens"] != binding.transport.max_tokens
            or payload["temperature"] != 0.0
            or payload["stream"] is not False
            or any(
                key in payload
                for key in ("thinking", "enable_thinking", "thinking_budget", "reasoning_effort")
            )
        ):
            raise TransportStop("Adapter attempted to change frozen request settings")
        result = binding.complete(payload["messages"], payload["model"])
    except (TransportStop, KeyError, TypeError):
        # The shared ledger retains the real provider status. The outer adapter
        # receives a terminal protocol response so its gateway retry loop stops.
        return httpx.Response(422, json={"error": {"message": "SiliconFlow stop"}}, request=record)
    return httpx.Response(200, json=result, request=record)
