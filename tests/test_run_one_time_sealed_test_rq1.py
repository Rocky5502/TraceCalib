import numpy as np
import pandas as pd

from scripts.run_one_time_sealed_test_rq1 import predict_frozen


def test_predict_frozen_matches_manual_logistic_transform() -> None:
    rows = pd.DataFrame({"x": [1.0, 3.0]})
    parameters = {
        "feature_fields": ["x"], "scaler_mean": [1.0], "scaler_scale": [2.0],
        "estimator_coef": [0.5], "estimator_intercept": -0.25,
        "calibrator_coef": 2.0, "calibrator_intercept": 0.1,
    }
    actual = predict_frozen(rows, parameters)
    raw = ((rows["x"].to_numpy() - 1.0) / 2.0) * 0.5 - 0.25
    expected = 1.0 / (1.0 + np.exp(-(raw * 2.0 + 0.1)))
    assert np.allclose(actual, expected)
