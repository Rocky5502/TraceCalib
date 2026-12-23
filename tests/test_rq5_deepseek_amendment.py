from __future__ import annotations

from pathlib import Path


def test_deepseek_thinking_change_is_explicit_and_scoped() -> None:
    source = Path("scripts/run_rq5_api_agentless_single.py").read_text(encoding="utf-8")
    assert 'request["thinking"] = {"type": "disabled"}' in source
    assert 'if self.server.deepseek_thinking_disabled:' in source
    assert 'if args.family != "deepseek":' in source
    assert 'amendment.get("status") != "FROZEN_APPROVED"' in source
