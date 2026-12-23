from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

from .redaction import redact_text
from .schema import RunRecord, TraceEvent


class AppendOnlyJsonlStore:
    """Append validated, redacted records without rewriting prior trace data."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def append_event(self, event: TraceEvent) -> None:
        self._append(event.model_dump(mode="json"))

    def append_run(self, run: RunRecord) -> None:
        self._append(run.model_dump(mode="json"))

    def _append(self, record: dict[str, object]) -> None:
        serialized = json.dumps(record, ensure_ascii=False, sort_keys=True)
        safe = redact_text(serialized)
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(safe + "\n")
