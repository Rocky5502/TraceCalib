from __future__ import annotations

import pytest

from tracecalib.control.rq3_calibration import (
    calibrate_policy_candidates,
    candidate_cost_vector,
    deterministic_random_seed,
    select_binary_threshold,
    select_stage_threshold,
)


def test_seed_is_deterministic_and_domain_separated() -> None:
    first = deterministic_random_seed("core-v1", "rq3")
    assert first == deterministic_random_seed("core-v1", "rq3")
    assert first != deterministic_random_seed("core-v1", "other")


def test_binary_threshold_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="both outcome classes"):
        select_binary_threshold(
            [0.2, 0.8], [True, True], [0.5], positive_if_high=True, tie_break="highest_threshold"
        )


def test_stage_threshold_maximizes_eligible_coverage_at_precision_floor() -> None:
    selected = select_stage_threshold(
        [0.45, 0.55, 0.75, 0.85],
        [False, True, True, True],
        [0.4, 0.5, 0.7, 0.8],
        minimum_precision=0.7,
    )
    assert selected["threshold"] == 0.4
    assert selected["selected"] == 4


def test_candidate_cost_vector_marks_unobserved_local_compute() -> None:
    result = candidate_cost_vector(
        [
            {
                "input_tokens": 100,
                "output_tokens": 10,
                "tests": 1,
                "wall_seconds": 20,
                "provider_cost_usd": 0,
                "local_gpu_seconds": None,
                "local_cpu_seconds": None,
            }
        ]
    )
    assert result["status"] == "CANDIDATE_NOT_FROZEN"
    assert result["weights"]["input_tokens"] == pytest.approx(0.01)
    assert "local_gpu_seconds" in result["unavailable_dimensions"]


def _prediction_artifact() -> dict[str, object]:
    return {
        "sealed_test_outcomes_used": False,
        "fit_partitions": ["train"],
        "rows": [
            {
                "partition": "calibration",
                "risk_score": 0.9,
                "final_confidence": 0.1,
                "failure": True,
                "stage_confidence": 0.8,
                "stage_correct": True,
            },
            {
                "partition": "calibration",
                "risk_score": 0.2,
                "final_confidence": 0.9,
                "failure": False,
                "stage_confidence": 0.5,
                "stage_correct": False,
            },
        ],
    }


def test_candidate_calibration_uses_train_fit_and_calibration_rows_only() -> None:
    result = calibrate_policy_candidates(
        _prediction_artifact(),
        risk_grid=[0.5, 0.8],
        final_confidence_grid=[0.2, 0.5],
        stage_confidence_grid=[0.5, 0.7],
        minimum_stage_precision=0.7,
        random_seed=7,
    )
    assert result["status"] == "CANDIDATE_NOT_FROZEN"
    assert result["risk_threshold"]["threshold"] == 0.8
    assert result["random_matched_budget"]["intervention_rate"] == 0.5


def test_candidate_calibration_rejects_test_or_unsealed_input() -> None:
    artifact = _prediction_artifact()
    artifact["rows"][0]["partition"] = "test"  # type: ignore[index]
    with pytest.raises(ValueError, match="calibration partition only"):
        calibrate_policy_candidates(
            artifact,
            risk_grid=[0.5],
            final_confidence_grid=[0.5],
            stage_confidence_grid=[0.5],
            minimum_stage_precision=0.5,
            random_seed=7,
        )

    artifact = _prediction_artifact()
    artifact["sealed_test_outcomes_used"] = True
    with pytest.raises(ValueError, match="explicitly unused"):
        calibrate_policy_candidates(
            artifact,
            risk_grid=[0.5],
            final_confidence_grid=[0.5],
            stage_confidence_grid=[0.5],
            minimum_stage_precision=0.5,
            random_seed=7,
        )


def test_stage_threshold_can_use_separate_locked_human_subset() -> None:
    artifact = _prediction_artifact()
    artifact["rows"] = [
        {"partition": "calibration", "risk_score": 0.9, "final_confidence": 0.1, "failure": True},
        {"partition": "calibration", "risk_score": 0.2, "final_confidence": 0.9, "failure": False},
    ]
    artifact["stage_rows"] = [
        {"partition": "calibration", "stage_confidence": 0.8, "stage_correct": True},
        {"partition": "calibration", "stage_confidence": 0.5, "stage_correct": False},
    ]
    result = calibrate_policy_candidates(
        artifact,
        risk_grid=[0.5, 0.8],
        final_confidence_grid=[0.2, 0.5],
        stage_confidence_grid=[0.5, 0.7],
        minimum_stage_precision=0.7,
        random_seed=7,
    )
    assert result["stage_confidence_threshold"]["threshold"] == 0.7
