from __future__ import annotations

import json
from pathlib import Path

from scripts.build_agentless_historical_screen_plan import build_plan


def test_build_plan_copies_identity_only(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_record.json").write_text(
        json.dumps(
            {
                "run_id": "run-1",
                "task_id": "org__repo-1",
                "model_id": "Qwen/Qwen3-8B",
                "agent_id": "agentless",
                "condition": "clean",
                "seed": 7,
                "resolved": True,
                "status": "completed_valid_success",
            }
        ),
        encoding="utf-8",
    )
    plan = build_plan(tmp_path)
    assert plan["cells"] == [
        {
            "run_id": "run-1",
            "instance_id": "org__repo-1",
            "model_key": "qwen3_8b",
            "agent_id": "agentless",
            "condition": "clean",
            "seed": 7,
        }
    ]
    assert "resolved" not in plan["cells"][0]
