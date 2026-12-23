from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "derive_rq5_api_main_mini_runner.py"
SPEC = importlib.util.spec_from_file_location("derive_rq5_api_main_mini_runner", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_frozen_source_hash_and_main_derivation(tmp_path: Path) -> None:
    source = ROOT / "scripts" / "run_rq5_api_mini_single.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == MODULE.FROZEN_SOURCE_SHA256
    output = tmp_path / "main_runner.py"
    derived_hash = MODULE.derive_file(source, output)
    text = output.read_text(encoding="utf-8")
    assert derived_hash == hashlib.sha256(output.read_bytes()).hexdigest()
    assert "api_main_primary" in text
    assert "api_main_probe" in text
    assert "accepted_model_ids" in text
    assert '"test_outcomes_read": False' in text
    assert "agent_smoke_primary" not in text
    assert "smoke_scope" not in text
    assert "problem_statement" in text
    assert "base_commit" in text
    ast.parse(text)


def test_derivation_refuses_source_drift(tmp_path: Path) -> None:
    source = tmp_path / "drifted.py"
    source.write_text("print('drift')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        MODULE.derive_file(source, tmp_path / "main.py")
