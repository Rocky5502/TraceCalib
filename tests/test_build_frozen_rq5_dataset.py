from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_frozen_rq5_dataset import build


def _inputs(tmp_path: Path, partition: str = "calibration") -> tuple[Path, ...]:
    families = {
        "qwen": ("org/qwen", "qrev"),
        "mistral": ("org/mistral", "mrev"),
        "gemma": ("org/gemma", "grev"),
    }
    features = []
    outcomes = []
    for family, (model_id, revision) in families.items():
        run_id = f"run-{family}"
        common = {
            "run_id": run_id,
            "task_id": "repo__task-1",
            "model_id": model_id,
            "model_revision": revision,
            "agent_id": "agentless",
            "condition": "clean",
            "seed": 1,
        }
        for checkpoint in (0.25, 0.5, 0.75, 1.0):
            features.append(
                common
                | {
                    "checkpoint": checkpoint,
                    "event_count": 2,
                    "uncertainty_mean_mean_token_entropy": 0.3,
                    "uncertainty_mean_mean_token_logprob": -0.2,
                    "uncertainty_mean_verbal_confidence": 0.7,
                }
            )
        outcomes.append(common | {"status": "completed_valid_success", "resolved": True})

    rq1 = tmp_path / "rq1.parquet"
    outcome_path = tmp_path / "outcomes.parquet"
    models = tmp_path / "models.yaml"
    tasks = tmp_path / "tasks.json"
    pd.DataFrame(features).to_parquet(rq1, index=False)
    pd.DataFrame(outcomes).to_parquet(outcome_path, index=False)
    models.write_text(
        "local_models:\n"
        + "".join(
            f"  {family}:\n    model_id: {model_id}\n    revision: {revision}\n"
            for family, (model_id, revision) in families.items()
        ),
        encoding="utf-8",
    )
    tasks.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "instance_id": "repo__task-1",
                        "repo": "repo/name",
                        "partition": partition,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return rq1, outcome_path, models, tasks


def test_builds_three_leakage_free_family_folds(tmp_path: Path) -> None:
    features, outcomes, audit = build(*_inputs(tmp_path))

    assert len(features) == 12
    assert len(outcomes) == 3
    assert audit["status"] == "PASS"
    assert len(audit["folds"]) == 3
    assert all(not fold["partition_role_run_id_overlap"] for fold in audit["folds"])
    assert all(not fold["fit_run_ids"] for fold in audit["folds"])
    assert all(len(fold["calibration_run_ids"]) == 2 for fold in audit["folds"])
    assert "resolved" not in features.columns
    assert "uncertainty_mean_mean_token_entropy" not in features.columns
    assert "uncertainty_mean_mean_token_logprob" not in features.columns
    assert "uncertainty_mean_verbal_confidence" in features.columns
    assert audit["production_readiness"]["ready_for_rq5_inference"] is False
    assert set(outcomes["model_family"]) == {"qwen", "mistral", "gemma"}


def test_refuses_sealed_test_outcomes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Sealed-test outcomes"):
        build(*_inputs(tmp_path, partition="test"))
