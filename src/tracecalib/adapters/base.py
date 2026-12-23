from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from tracecalib.instrumentation.schema import TraceEvent


@dataclass(frozen=True, slots=True)
class AdapterContext:
    run_id: str
    task_id: str
    repository: str
    agent_id: str
    model_id: str
    provider: str
    seed: int


class TraceAdapter(ABC):
    def __init__(self, context: AdapterContext):
        self.context = context

    def normalize(self, events: Iterable[Mapping[str, Any]]) -> list[TraceEvent]:
        native = list(events)
        total = max(len(native), 1)
        return [self.normalize_event(event, index, total) for index, event in enumerate(native)]

    @abstractmethod
    def normalize_event(
        self, event: Mapping[str, Any], index: int, total: int
    ) -> TraceEvent:
        raise NotImplementedError

    def common_fields(self, index: int, total: int) -> dict[str, Any]:
        return {
            "run_id": self.context.run_id,
            "step_id": index,
            "progress": min(1.0, (index + 1) / total),
            "agent_id": self.context.agent_id,
            "model_id": self.context.model_id,
            "provider": self.context.provider,
            "task_id": self.context.task_id,
            "repository": self.context.repository,
            "seed": self.context.seed,
        }
