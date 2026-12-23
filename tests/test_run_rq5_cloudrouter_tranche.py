import os
from types import SimpleNamespace

import pytest

from scripts import run_rq5_cloudrouter_tranche as tranche
from scripts.rq5_cloudrouter_budget import BudgetStop


def test_provider_stop_preserves_first_claim_and_prevents_next_cell(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tranche.sys, "platform", "linux")
    monkeypatch.setattr(tranche, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(tranche, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(tranche.wiring, "STATE", tmp_path)
    monkeypatch.setattr(tranche.wiring, "LIVE_CHECK", tmp_path / "live.json")
    tranche.write_new(tranche.wiring.LIVE_CHECK, {"finished_at_utc": "fixture"})
    monkeypatch.setattr(tranche.wiring, "verify_live_check", lambda _: None)
    monkeypatch.setattr(tranche, "verify_preparation", lambda *_: ({}, {}))
    monkeypatch.setattr(tranche, "repository_candidates", lambda _: [])
    monkeypatch.setattr(tranche, "scan_paths", lambda *_: {"passed": True})
    monkeypatch.setattr(tranche.wiring, "open_budget", lambda *_: SimpleNamespace(rates={}))
    harness = tmp_path / ".venv-harness-wsl/bin/python"
    harness.parent.mkdir(parents=True)
    harness.touch()
    cells = [
        {"run_id": run_id, "instance_id": "fixture", "family": "deepseek",
         "agent": "mini_swe_agent", "condition": "clean"} for run_id in ("first", "second")
    ]
    commands = []

    def stop(command, *, env, **_):
        assert env["PYTHONPATH"].split(os.pathsep) == [str(tmp_path), str(tmp_path / "src")]
        commands.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(tranche.subprocess, "run", stop)
    with pytest.raises(BudgetStop, match="raw attempt was preserved"):
        tranche.run({"cells": cells}, {}, "fixture", "plan-fixture")
    assert [path.stem for path in tranche.CLAIMS.iterdir()] == ["first"]
    assert len(commands) == 1 and "first" in commands[0] and "second" not in commands[0]

    with pytest.raises(BudgetStop, match="reconciliation"):
        tranche.run({"cells": cells}, {}, "fixture", "plan-fixture")
    assert len(commands) == 1
