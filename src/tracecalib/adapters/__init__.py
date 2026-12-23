"""Normalize upstream agent events into the TraceCalib-SE schema."""

from .agentless import AgentlessAdapter
from .base import AdapterContext
from .mini_swe_agent import MiniSweAgentAdapter

__all__ = ["AdapterContext", "AgentlessAdapter", "MiniSweAgentAdapter"]
