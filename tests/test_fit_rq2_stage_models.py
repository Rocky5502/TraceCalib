import numpy as np
import pandas as pd

from scripts.fit_rq2_stage_models import (
    CLASSES,
    ScalarRiskSpline,
    calibrated_probabilities,
    metrics,
    temperature_scale,
)


def test_scalar_risk_spline_has_frozen_equal_capacity_width() -> None:
    values = np.asarray(
        [[0.1 * row, -0.2 * row, row % 2, 1.0 - 0.05 * row, 0.9 - 0.03 * row] for row in range(12)]
    )
    transformed = ScalarRiskSpline().fit_transform(values)
    assert transformed.shape == (12, 7)
    assert np.isfinite(transformed).all()


def test_temperature_scaling_preserves_probability_contract() -> None:
    probabilities = np.asarray(
        [
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.1, 0.1, 0.7],
        ]
    )
    truth = np.asarray(CLASSES)
    temperature = temperature_scale(probabilities, truth)
    calibrated = calibrated_probabilities(probabilities, temperature)
    assert 0.05 <= temperature <= 10.0
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    summary, per_class = metrics(truth, calibrated)
    assert summary["macro_f1"] == 1.0
    assert len(per_class) == 4
