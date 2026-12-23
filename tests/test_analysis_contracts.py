from __future__ import annotations

import pandas as pd
import pytest

from tracecalib.analysis.contracts import (
    build_lomo_fold_contract,
    validate_lomo_rows,
    validate_online_features,
)


def test_online_guard_rejects_outcome_and_incomplete_checkpoint_grid() -> None:
    frame = pd.DataFrame(
        {
            "run_id": ["r1"],
            "checkpoint": [0.25],
            "model_id": ["model"],
            "agent_id": ["agent"],
            "resolved": [False],
        }
    )
    with pytest.raises(ValueError, match="offline outcomes leaked"):
        validate_online_features(frame)

    with pytest.raises(ValueError, match="checkpoint grid"):
        validate_online_features(frame.drop(columns="resolved"))


def test_lomo_guard_rejects_target_family_and_wrong_partition() -> None:
    target = pd.DataFrame(
        {"run_id": ["r1"], "model_family": ["qwen"], "partition": ["train"]}
    )
    with pytest.raises(ValueError, match="target family"):
        validate_lomo_rows(target, target_family="qwen", role="fit")

    test = target.assign(model_family="mistral", partition="test")
    with pytest.raises(ValueError, match="must come only from train"):
        validate_lomo_rows(test, target_family="qwen", role="fit")


def test_lomo_contract_refuses_any_sealed_test_outcome() -> None:
    outcomes = pd.DataFrame(
        {"run_id": ["r1"], "model_family": ["mistral"], "partition": ["test"]}
    )
    with pytest.raises(ValueError, match="Sealed-test outcomes"):
        build_lomo_fold_contract(outcomes, target_family="qwen")


def test_lomo_contract_separates_fit_and_calibration() -> None:
    outcomes = pd.DataFrame(
        {
            "run_id": ["fit", "cal", "target"],
            "model_family": ["mistral", "gemma", "qwen"],
            "partition": ["train", "calibration", "calibration"],
        }
    )
    contract = build_lomo_fold_contract(outcomes, target_family="qwen")
    assert contract["fit_run_ids"] == ["fit"]
    assert contract["calibration_run_ids"] == ["cal"]
    assert contract["sealed_test_run_ids"] == []
    assert contract["evaluation_ready"] is False
