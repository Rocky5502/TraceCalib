import numpy as np
import pandas as pd

from scripts.build_rq3_calibration_signals import build


def _params() -> dict:
    return {
        "status": "FROZEN_TRAIN_FIT_CALIBRATION_CALIBRATED",
        "models": {
            "tracecalib_se": {
                "1.0": {
                    "feature_fields": ["x"],
                    "scaler_mean": [0.0],
                    "scaler_scale": [1.0],
                    "estimator_coef": [1.0],
                    "estimator_intercept": 0.0,
                    "calibrator_coef": 1.0,
                    "calibrator_intercept": 0.0,
                }
            }
        },
    }


def test_build_requires_full_frozen_calibration_census() -> None:
    ids = [f"r{i:03d}" for i in range(238)]
    features = pd.DataFrame(
        {
            "run_id": ids,
            "task_id": ids,
            "repository": "repo",
            "condition": "clean",
            "agent_id": "agent",
            "model_id": "model",
            "partition": "calibration",
            "checkpoint": 1.0,
            "x": np.linspace(-1, 1, 238),
        }
    )
    outcomes = pd.DataFrame(
        {"run_id": ids, "partition": "calibration", "resolved": [False] * 237 + [True]}
    )
    stage_ids = ids[:43]
    stage_predictions = pd.DataFrame(
        {
            "method": "full_decomposed_tracecalib",
            "partition": "calibration",
            "run_id": stage_ids,
            "task_id": stage_ids,
            "repository": "repo",
            "condition": "clean",
            "agent_id": "agent",
            "model_id": "model",
            "prob_retrieval": 0.8,
            "prob_planning": 0.1,
            "prob_execution": 0.05,
            "prob_repair": 0.05,
            "predicted_stage": "retrieval",
        }
    )
    targets = pd.DataFrame(
        {
            "run_id": stage_ids,
            "packet_id": [f"p{i}" for i in range(43)],
            "partition": "calibration",
            "final_stage": "retrieval",
            "resolution_source": "human",
        }
    )
    risk, stage = build(features, outcomes, _params(), stage_predictions, targets)
    assert len(risk) == 238
    assert len(stage) == 43
    assert stage["stage_correct"].all()
