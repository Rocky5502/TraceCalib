from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "derive_rq5_api_main_agentless_runner.py"
SPEC = importlib.util.spec_from_file_location("derive_rq5_api_main_agentless_runner", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_derives_outcome_blind_main_agentless_runners(tmp_path: Path) -> None:
    outer = ROOT / "scripts" / "run_rq5_api_agentless_single.py"
    core = ROOT / "scripts" / "run_agentless_single.py"
    assert hashlib.sha256(outer.read_bytes()).hexdigest() == MODULE.OUTER_SOURCE_SHA256
    assert hashlib.sha256(core.read_bytes()).hexdigest() == MODULE.CORE_SOURCE_SHA256
    hashes = MODULE.derive_files(outer, core, tmp_path)
    outer_text = (tmp_path / "run_rq5_api_main_agentless_single.py").read_text(encoding="utf-8")
    core_text = (tmp_path / "run_rq5_api_main_agentless_core.py").read_text(encoding="utf-8")
    assert set(hashes) == {"outer", "core"}
    assert "api_main_agentless_primary" in outer_text
    assert "accepted_model_ids" in outer_text
    assert '"test_outcomes_read": False' in outer_text
    assert 'technical_exclusion = status == "protocol_exclusion"' in outer_text
    assert '"provider_failure"' in outer_text
    assert "if not source.is_file()" in outer_text
    assert "columns=allowed" in core_text
    assert "filters=" in core_text
    assert "agent_smoke_agentless" not in outer_text
    ast.parse(outer_text)
    ast.parse(core_text)
