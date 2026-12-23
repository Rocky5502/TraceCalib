from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_rq5_local_lomo.py"
SPEC = importlib.util.spec_from_file_location("score_rq5_local_lomo", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _model() -> dict:
    return {
        "predictor_fields": ["signal"],
        "scaler_mean": [1.0],
        "scaler_scale": [2.0],
        "estimator_coef": [0.5],
        "estimator_intercept": 0.1,
        "calibrator_coef": 1.2,
        "calibrator_intercept": -0.2,
    }


def _bundle(*, frozen: bool = True) -> dict:
    families = ["alpha", "beta", "gamma"]
    folds = {
        family: {
            "target_family_seen_during_fit_or_calibration": False,
            "models_by_checkpoint": {"1.0": _model()},
        }
        for family in families
    }
    return {
        "status": "FROZEN_TRAIN_CAL_ONLY" if frozen else "PREPARED_TRAIN_CAL_ONLY",
        "protocol_ready_for_sealed_evaluation": frozen,
        "target_specific_retuning_allowed": False,
        "families": families,
        "checkpoints": [1.0],
        "predictor_fields": ["signal"],
        "folds": folds,
        "pooled_reference_models_by_checkpoint": {"1.0": _model()},
    }


def _exploratory_bundle() -> dict:
    bundle = _bundle()
    bundle.update(
        {
            "status": "FROZEN_TRAIN_CAL_ONLY_EXPLORATORY",
            "protocol_ready_for_sealed_evaluation": False,
            "analysis_role": "exploratory_descriptive_estimation",
            "confirmatory_non_inferiority_claim_allowed": False,
            "non_inferiority_margin": None,
            "authorized_for_one_time_exploratory_scoring": True,
        }
    )
    return bundle


def _features() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "run_id": f"{family}-run",
                "task_id": f"{family}-task",
                "model_family": family,
                "checkpoint": 1.0,
                "partition": "test",
                "signal": index + 0.5,
            }
            for index, family in enumerate(("alpha", "beta", "gamma"))
        ]
    )


def test_scores_held_out_and_pooled_reference_without_outcomes() -> None:
    result = MODULE.score_lomo_features(_bundle(), _features())

    assert len(result) == 6
    assert set(result["evaluation_mode"]) == {"held_out", "in_family"}
    assert result["risk_score"].between(0.0, 1.0).all()
    assert "y_true" not in result
    assert "resolved" not in result


def test_rejects_pre_freeze_candidate_bundle() -> None:
    with pytest.raises(ValueError, match="not prospectively frozen"):
        MODULE.score_lomo_features(_bundle(frozen=False), _features())


def test_scores_authorized_exploratory_bundle_without_margin() -> None:
    result = MODULE.score_lomo_features(_exploratory_bundle(), _features())
    assert len(result) == 6


def test_rejects_exploratory_bundle_with_posthoc_margin() -> None:
    bundle = _exploratory_bundle()
    bundle["non_inferiority_margin"] = 0.1
    with pytest.raises(ValueError, match="cannot contain"):
        MODULE.score_lomo_features(bundle, _features())


def test_rejects_outcome_bearing_features() -> None:
    features = _features()
    features["resolved"] = False
    with pytest.raises(ValueError, match="outcome leakage"):
        MODULE.score_lomo_features(_bundle(), features)


def test_rejects_non_test_features() -> None:
    features = _features()
    features["partition"] = "calibration"
    with pytest.raises(ValueError, match="TEST features only"):
        MODULE.score_lomo_features(_bundle(), features)
