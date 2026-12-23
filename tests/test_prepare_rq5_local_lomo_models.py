from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_rq5_local_lomo_models.py"
SPEC = importlib.util.spec_from_file_location("prepare_rq5_local_lomo_models", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    feature_rows = []
    outcome_rows = []
    for family_index, family in enumerate(("alpha", "beta", "gamma")):
        for partition in ("train", "calibration"):
            for sample in range(4):
                run_id = f"{family}-{partition}-{sample}"
                resolved = sample % 2 == 0
                outcome_rows.append(
                    {
                        "run_id": run_id,
                        "partition": partition,
                        "model_family": family,
                        "resolved": resolved,
                    }
                )
                for checkpoint in (0.5, 1.0):
                    feature_rows.append(
                        {
                            "run_id": run_id,
                            "partition": partition,
                            "model_family": family,
                            "checkpoint": checkpoint,
                            "signal": family_index + sample + checkpoint,
                            "observed_progress": checkpoint,
                        }
                    )
    audit = {
        "status": "PASS",
        "families": ["alpha", "beta", "gamma"],
        "black_box_common_predictor_fields": ["signal", "observed_progress"],
    }
    protocol = {
        "status": "PRE_FREEZE",
        "statistics": {"non_inferiority_margin": "TO_FREEZE_BEFORE_SEALED_TEST"},
    }
    return pd.DataFrame(feature_rows), pd.DataFrame(outcome_rows), audit, protocol


def test_prepares_three_lomo_folds_without_target_leakage() -> None:
    features, outcomes, audit, protocol = _inputs()
    bundle = MODULE.prepare_candidate_bundle(features, outcomes, audit, protocol)

    assert bundle["status"] == "PREPARED_TRAIN_CAL_ONLY"
    assert bundle["publication_eligible"] is False
    assert bundle["test_outcomes_read"] is False
    assert set(bundle["folds"]) == {"alpha", "beta", "gamma"}
    for target, fold in bundle["folds"].items():
        assert target not in fold["fit_families"]
        assert fold["target_family_seen_during_fit_or_calibration"] is False
        assert set(fold["models_by_checkpoint"]) == {"0.5", "1.0"}


def test_rejects_test_outcomes() -> None:
    features, outcomes, audit, protocol = _inputs()
    outcomes.loc[0, "partition"] = "test"
    with pytest.raises(ValueError, match="sealed TEST"):
        MODULE.prepare_candidate_bundle(features, outcomes, audit, protocol)


def test_ignores_test_features_without_test_outcomes() -> None:
    features, outcomes, audit, protocol = _inputs()
    test_row = features.iloc[[0]].copy()
    test_row["run_id"] = "sealed-test-feature"
    test_row["partition"] = "test"
    features = pd.concat([features, test_row], ignore_index=True)

    bundle = MODULE.prepare_candidate_bundle(features, outcomes, audit, protocol)

    assert bundle["test_outcomes_read"] is False
    assert bundle["test_feature_rows_ignored_during_fit"] == 1


def test_rejects_outcome_leakage_in_features() -> None:
    features, outcomes, audit, protocol = _inputs()
    features["resolved"] = False
    with pytest.raises(ValueError, match="outcome leakage"):
        MODULE.prepare_candidate_bundle(features, outcomes, audit, protocol)
