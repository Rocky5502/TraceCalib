"""Capture mutually independent Mini-SWE branches at a completed step boundary."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from tracecalib.control.rq3 import ResourceUsage

if TYPE_CHECKING:
    from minisweagent.agents.default import DefaultAgent


@dataclass(frozen=True)
class MiniSweCheckpoint:
    """Immutable copy of native state and the resource baseline for one Docker snapshot."""

    payload: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()

    @classmethod
    def capture(
        cls,
        agent: DefaultAgent,
        *,
        image_id: str,
        usage: ResourceUsage,
    ) -> MiniSweCheckpoint:
        if not agent.messages or agent.messages[-1]["role"] not in {"user", "tool"}:
            raise ValueError("Capture requires a complete, nonterminal Mini-SWE step boundary")
        state = {
            "image_id": image_id,
            "agent_config": agent.config.model_dump(mode="json", exclude={"output_path"}),
            "messages": agent.messages,
            "template_vars": agent.extra_template_vars,
            "n_calls": agent.n_calls,
            "cost": agent.cost,
            "n_consecutive_format_errors": agent.n_consecutive_format_errors,
            "elapsed_seconds": max(0.0, time.time() - agent._start_time),
            "usage": asdict(usage),
        }
        payload = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return cls(payload.encode("utf-8"))

    def restore(self, agent: DefaultAgent, *, image_id: str) -> ResourceUsage:
        """Load an independent copy after the caller verifies the container image ID."""
        state = json.loads(self.payload)
        if state["image_id"] != image_id:
            raise ValueError("Mini-SWE checkpoint does not belong to this filesystem snapshot")
        if state["agent_config"] != agent.config.model_dump(mode="json", exclude={"output_path"}):
            raise ValueError("Mini-SWE checkpoint agent configuration changed")
        if agent.messages or agent.n_calls or agent.cost or agent.n_consecutive_format_errors:
            raise ValueError("A Mini-SWE checkpoint can only restore into a fresh agent")
        usage = ResourceUsage(**state["usage"])
        agent.messages = state["messages"]
        agent.extra_template_vars = state["template_vars"]
        agent.n_calls = state["n_calls"]
        agent.cost = state["cost"]
        agent.n_consecutive_format_errors = state["n_consecutive_format_errors"]
        agent._start_time = time.time() - state["elapsed_seconds"]
        return usage
