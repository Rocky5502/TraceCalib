from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_rq3_calibration_dataset import build as build_dataset
from scripts.build_rq3_matched_budget_manifest import build as build_matched
from scripts.freeze_rq3_authorized_amendment import _cost_vector
from scripts.freeze_rq3_cost_vector import freeze as freeze_cost
from scripts.freeze_rq3_thresholds import freeze as freeze_thresholds


def test_calibration_dataset_is_outcome_free(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    run_dir.mkdir()
    (run_dir / "run_record.json").write_text(
        json.dumps({"input_tokens": 10, "output_tokens": 2, "tests_run": 1, "wall_seconds": 3}),
        encoding="utf-8",
    )
    features = pd.DataFrame(
        [{"run_id": "run-1", "checkpoint": 1.0, "partition": "train", "feature": 1.0}]
    )
    frame, manifest = build_dataset(features, tmp_path)
    assert len(frame) == 1
    assert manifest["sealed_test_rows"] == 0
    assert "resolved" not in frame


def test_current_population_blocks_threshold_and_cost_freeze() -> None:
    readiness = {"status": "BLOCKED", "population_ready": False}
    with pytest.raises(ValueError, match="population gate"):
        freeze_thresholds(readiness, {}, {})
    with pytest.raises(ValueError, match="population gate"):
        freeze_cost(readiness, {})


def test_matched_budget_requires_frozen_thresholds() -> None:
    with pytest.raises(ValueError, match="must be frozen"):
        build_matched({"cells": []}, {"status": "CANDIDATE_NOT_FROZEN"})


def test_matched_budget_assignment_is_deterministic() -> None:
    paired = {"cells": [{"source_run_id": "run-1"}, {"source_run_id": "run-2"}]}
    thresholds = {
        "status": "FROZEN",
        "random_matched_budget": {"intervention_rate": 0.5, "random_seed": 7},
    }
    assert build_matched(paired, thresholds) == build_matched(paired, thresholds)


def test_amended_resource_freeze_rejects_test_feedback_and_duplicate_rows() -> None:
    resources = pd.DataFrame(
        {
            "run_id": ["train-1", "cal-1"],
            "partition": ["train", "calibration"],
            "checkpoint": [1.0, 1.0],
            "resource_input_tokens": [10, 30],
            "resource_output_tokens": [2, 4],
            "resource_tests_run": [0, 2],
            "resource_wall_seconds": [5.0, 7.0],
            "resource_estimated_cost_usd": [0.0, 0.0],
        }
    )
    assert _cost_vector(resources)["normalization_references"]["input_tokens"] == 20.0
    with pytest.raises(ValueError, match="TRAIN/CAL only"):
        _cost_vector(resources.assign(partition=["train", "test"]))
    with pytest.raises(ValueError, match="outcome-free"):
        _cost_vector(resources.assign(resolved=[False, True]))
    with pytest.raises(ValueError, match="one terminal row"):
        _cost_vector(pd.concat([resources, resources]))
    with pytest.raises(ValueError, match="invalid primary RQ3 resource field"):
        _cost_vector(resources.assign(resource_input_tokens=[10, float("inf")]))
