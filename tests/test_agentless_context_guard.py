from pathlib import Path
from types import SimpleNamespace

import pytest

from tracecalib.instrumentation.agentless_context_guard import (
    AgentlessContextGuardExceeded,
    AgentlessStagedContextGuard,
)


class _Encoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _config(words: int) -> dict:
    return {"messages": [{"role": "user", "content": "x " * words}]}


def _response(output_tokens: int = 3) -> SimpleNamespace:
    return SimpleNamespace(usage=SimpleNamespace(completion_tokens=output_tokens))


def test_stage1_runs_then_exact_cap_downstream_is_allowed(tmp_path: Path) -> None:
    guard = AgentlessStagedContextGuard(
        cap=4, log_path=tmp_path / "guard.jsonl", encoding=_Encoding()
    )
    guard.request(_config(7), lambda _: _response())
    guard.complete_stage1(["src/a.py"])
    guard.request(_config(4), lambda _: _response(2))

    assert guard.accounting["localization_screen"]["input_tokens"] == 7
    assert guard.accounting["downstream"]["input_tokens"] == 4
    assert guard.accounting["downstream"]["output_tokens"] == 2
    assert len((tmp_path / "guard.jsonl").read_text().splitlines()) == 5


def test_above_cap_downstream_is_never_transmitted(tmp_path: Path) -> None:
    guard = AgentlessStagedContextGuard(
        cap=4, log_path=tmp_path / "guard.jsonl", encoding=_Encoding()
    )
    sent: list[dict] = []
    guard.request(_config(2), lambda config: sent.append(config) or _response())
    guard.complete_stage1(["src/a.py"])
    with pytest.raises(AgentlessContextGuardExceeded):
        guard.request(_config(5), lambda config: sent.append(config) or _response())

    assert len(sent) == 1
    assert guard.accounting["replacement_screening"]["requests"] == 0
