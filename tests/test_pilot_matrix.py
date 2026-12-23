from pathlib import Path

import pytest

from tracecalib.pilot.matrix import build_matrix, cell_state


def test_scientific_pilot_matrix_has_144_unique_cells() -> None:
    tasks = [f"repo{index}__issue-{index}" for index in range(12)]

    cells = build_matrix(tasks)

    assert len(cells) == 144
    assert len({cell.run_id for cell in cells}) == 144
    assert {(cell.agent_id, cell.model_key, cell.condition) for cell in cells} == {
        (agent, model, condition)
        for agent in ("mini_swe_agent", "agentless")
        for model in ("qwen3_8b", "mistral_7b_instruct_v03")
        for condition in (
            "clean",
            "ambiguous_specification",
            "retrieval_degradation",
        )
    }


def test_matrix_rejects_duplicate_tasks() -> None:
    with pytest.raises(ValueError, match="nonempty and unique"):
        build_matrix(["repo__issue-1", "repo__issue-1"])


def test_cell_state_is_resumable(tmp_path: Path) -> None:
    cell = build_matrix(["repo__issue-1"], agents=["agentless"], model_keys=["qwen3_8b"])[0]
    assert cell_state(cell, tmp_path) == "pending"
    run_dir = tmp_path / cell.run_id
    run_dir.mkdir()
    assert cell_state(cell, tmp_path) == "partial"
    (run_dir / "run_record.json").write_text("{}", encoding="utf-8")
    (run_dir / "prediction.json").write_text("[]", encoding="utf-8")
    assert cell_state(cell, tmp_path) == "awaiting_evaluation"
    (run_dir / "evaluation").mkdir()
    (run_dir / "evaluation" / "summary.json").write_text("{}", encoding="utf-8")
    assert cell_state(cell, tmp_path) == "evaluated"
