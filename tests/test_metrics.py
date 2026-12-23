from __future__ import annotations

import math

import numpy as np
import pytest

from tracecalib.evaluation.metrics import (
    adaptive_calibration_error,
    binary_metrics,
    negative_log_likelihood,
)


def test_binary_metrics_cover_frozen_rq1_probability_metrics() -> None:
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], bins=2)

    assert metrics.auroc == 1.0
    assert metrics.auprc == 1.0
    assert metrics.brier == pytest.approx(0.025)
    assert metrics.nll == pytest.approx(negative_log_likelihood([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]))
    assert metrics.ace == pytest.approx(
        adaptive_calibration_error([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], bins=2)
    )


@pytest.mark.parametrize(
    ("outcomes", "scores", "message"),
    [
        ([0, 1], [0.2], "identical shape"),
        ([0, 2], [0.2, 0.8], "binary"),
        ([0, 1], [0.2, np.nan], "finite"),
    ],
)
def test_probability_metrics_reject_invalid_inputs(outcomes, scores, message) -> None:
    with pytest.raises(ValueError, match=message):
        negative_log_likelihood(outcomes, scores)


def test_negative_log_likelihood_is_finite_at_probability_boundaries() -> None:
    assert math.isfinite(negative_log_likelihood([0, 1], [0.0, 1.0]))
