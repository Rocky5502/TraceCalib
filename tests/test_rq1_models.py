from __future__ import annotations

import pandas as pd
import pytest

from tracecalib.analysis.rq1_models import METHOD_FEATURES, fit_rq1_risk_model


def _data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    outcomes = []
    for partition in ("train", "calibration"):
        for index in range(8):
            run_id = f"{partition}-{index}"
            resolved = index % 2 == 0
            outcomes.append({"run_id": run_id, "partition": partition, "resolved": resolved})
            for checkpoint in (0.25, 0.5, 0.75, 1.0):
                row = {
                    "run_id": run_id,
                    "partition": partition,
                    "checkpoint": checkpoint,
                }
                for field in set().union(*map(set, METHOD_FEATURES.values())):
                    row[field] = float(index + checkpoint)
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(outcomes)


@pytest.mark.parametrize("method", ["scalar_temporal_model", "tracecalib_se"])
def test_fit_and_calibrate_only_on_unsealed_partitions(method: str) -> None:
    features, outcomes = _data()
    model = fit_rq1_risk_model(
        features,
        outcomes,
        method=method,  # type: ignore[arg-type]
        checkpoint=0.5,
    )
    calibration = features[
        (features["partition"] == "calibration") & (features["checkpoint"] == 0.5)
    ]
    scores = model.predict_failure_probability(calibration)
    assert len(scores) == 8
    assert ((scores >= 0.0) & (scores <= 1.0)).all()


def test_fit_refuses_sealed_test_features_and_outcomes() -> None:
    features, outcomes = _data()
    test_features = features.iloc[:4].assign(partition="test")
    with pytest.raises(ValueError, match="sealed or unknown feature partition"):
        fit_rq1_risk_model(
            pd.concat([features, test_features]),
            outcomes,
            method="scalar_temporal_model",
            checkpoint=0.5,
        )
    with pytest.raises(ValueError, match="sealed or unknown outcome partition"):
        fit_rq1_risk_model(
            features,
            pd.concat([outcomes, outcomes.iloc[:1].assign(run_id="test", partition="test")]),
            method="scalar_temporal_model",
            checkpoint=0.5,
        )


def test_fit_refuses_outcome_leakage_in_features() -> None:
    features, outcomes = _data()
    with pytest.raises(ValueError, match="outcomes leaked"):
        fit_rq1_risk_model(
            features.assign(resolved=False),
            outcomes,
            method="tracecalib_se",
            checkpoint=0.5,
        )
