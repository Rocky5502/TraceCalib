from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_final_resource_accounting import AGENT_ORDER, MODEL_ORDER, build


def _record(run_id: str, agent: str, model: str, index: int) -> dict:
    return {
        "run_id": run_id,
        "status": "completed_valid_success" if index == 0 else "completed_valid_agent_failure",
        "resolved": index == 0,
        "agent_id": agent,
        "model_id": model,
        "input_tokens": 100 + index,
        "output_tokens": 10 + index,
        "tool_calls": index,
        "tests_run": index + 1,
        "wall_seconds": 60.0 + index,
        "estimated_cost_usd": 0.0,
    }


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    run_root = tmp_path / "runs"
    run_ids = []
    index = 0
    for agent in AGENT_ORDER:
        for model in MODEL_ORDER:
            run_id = f"run-{index}"
            path = run_root / run_id
            path.mkdir(parents=True)
            (path / "run_record.json").write_text(
                json.dumps(_record(run_id, agent, model, index)), encoding="utf-8"
            )
            run_ids.append(run_id)
            index += 1
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"accepted_valid_run_count": len(run_ids), "run_ids": run_ids}),
        encoding="utf-8",
    )
    return manifest, run_root


def test_builds_exact_six_group_accounting(tmp_path: Path) -> None:
    manifest, run_root = _fixture(tmp_path)
    output = tmp_path / "out"
    payload = build(manifest, run_root, output)
    table = pd.read_csv(output / "core_resource_accounting.csv")

    assert payload["accepted_run_count"] == 6
    assert table["valid_runs"].sum() == 6
    assert table["input_tokens"].sum() == sum(100 + index for index in range(6))
    assert payload["totals"]["accelerator_wall_hours"] == pytest.approx(
        sum(60 + index for index in range(6)) / 3600
    )
    tex = (output / "core_resource_accounting.tex").read_text(encoding="utf-8")
    assert "Local core total & 6" in tex
    assert "API" not in tex


def test_rejects_duplicate_manifest_ids(tmp_path: Path) -> None:
    manifest, run_root = _fixture(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["run_ids"].append(payload["run_ids"][0])
    payload["accepted_valid_run_count"] += 1
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        build(manifest, run_root, tmp_path / "out")
