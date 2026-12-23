import pandas as pd
from scripts.freeze_rq1_models import METHOD_FEATURES, freeze_models


def _inputs(partition_override: str | None = None):
    feature_rows = []
    outcomes = []
    all_fields = sorted(set().union(*map(set, METHOD_FEATURES.values())))
    for partition in ("train", "calibration"):
        for index in range(6):
            run_id = f"{partition}-{index}"
            outcomes.append({"run_id": run_id, "partition": partition, "resolved": index % 2 == 0})
            for checkpoint in (0.25, 0.5, 0.75, 1.0):
                row = {"run_id": run_id, "partition": partition_override or partition, "checkpoint": checkpoint}
                row.update({field: float(index + checkpoint) for field in all_fields})
                feature_rows.append(row)
    return pd.DataFrame(feature_rows), pd.DataFrame(outcomes)


def test_freezes_all_methods_and_checkpoints_without_test() -> None:
    features, outcomes = _inputs()
    payload = freeze_models(features, outcomes)
    assert payload["status"] == "FROZEN_TRAIN_FIT_CALIBRATION_CALIBRATED"
    assert payload["method_count"] == 7
    assert all(len(checkpoints) == 4 for checkpoints in payload["models"].values())
    assert payload["test_outcomes_read"] is False


def test_ignores_outcome_blind_test_features_during_fit() -> None:
    features, outcomes = _inputs(partition_override="test")
    features["run_id"] = "sealed-" + features["run_id"]
    train_cal, outcomes = _inputs()
    payload = freeze_models(pd.concat([train_cal, features], ignore_index=True), outcomes)
    assert payload["test_feature_rows_ignored_during_fit"] == len(features)
    assert payload["test_outcomes_read"] is False
