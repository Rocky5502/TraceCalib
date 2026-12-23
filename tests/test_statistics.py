from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracecalib.evaluation.statistics import (
    MULTIPLE_TESTING_COLUMNS,
    SENSITIVITY_ANALYSIS_COLUMNS,
    aggregate_repeated_predictions,
    aggregate_repeated_seed_pairs,
    apply_holm_to_registry,
    calibration_confidence_intervals,
    cliffs_delta,
    clustered_bootstrap_interval,
    delong_roc_comparison,
    holm_adjust,
    paired_task_comparison,
    validate_multiple_testing_registry,
    validate_sensitivity_analysis_registry,
    write_multiple_testing_registry,
)


def test_holm_adjust_preserves_order_and_enforces_monotonic_step_down() -> None:
    adjusted = holm_adjust([0.04, 0.01, 0.03])

    assert adjusted == pytest.approx([0.06, 0.03, 0.06])


def test_clustered_bootstrap_is_reproducible_and_resamples_whole_repositories() -> None:
    frame = pd.DataFrame(
        {
            "repository": ["a", "a", "b", "b", "c", "c"],
            "value": [0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
        }
    )
    seen_cluster_counts: list[dict[float, int]] = []

    def statistic(sample: pd.DataFrame) -> float:
        counts = sample.groupby("value").size().to_dict()
        seen_cluster_counts.append(counts)
        return float(sample["value"].mean())

    first = clustered_bootstrap_interval(
        frame,
        cluster="repository",
        statistic=statistic,
        resamples=100,
        seed=7,
    )
    second = clustered_bootstrap_interval(
        frame,
        cluster="repository",
        statistic=lambda sample: float(sample["value"].mean()),
        resamples=100,
        seed=7,
    )

    assert first == second
    assert first.estimate == pytest.approx(1.0)
    assert first.cluster_count == 3
    assert all(all(count % 2 == 0 for count in draw.values()) for draw in seen_cluster_counts)


def test_statistics_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="p-values"):
        holm_adjust([0.1, np.nan])
    with pytest.raises(ValueError, match="two clusters"):
        clustered_bootstrap_interval(
            pd.DataFrame({"repository": ["only"], "value": [1.0]}),
            cluster="repository",
            statistic=lambda sample: float(sample["value"].mean()),
        )


def _paired_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for repository, task, improvement in (
        ("repo-a", "task-a", 1.0),
        ("repo-b", "task-b", 2.0),
        ("repo-c", "task-c", 3.0),
    ):
        for repeat_seed, baseline in ((1, 10.0), (2, 14.0)):
            rows.extend(
                [
                    {
                        "repository": repository,
                        "task_id": task,
                        "seed": repeat_seed,
                        "condition": "control",
                        "value": baseline,
                    },
                    {
                        "repository": repository,
                        "task_id": task,
                        "seed": repeat_seed,
                        "condition": "policy",
                        "value": baseline + improvement,
                    },
                ]
            )
    return pd.DataFrame(rows)


def test_paired_comparison_averages_repeated_seeds_and_flips_by_repository() -> None:
    task_level = aggregate_repeated_seed_pairs(
        _paired_fixture(), baseline="control", treatment="policy"
    )
    result = paired_task_comparison(
        _paired_fixture(),
        baseline="control",
        treatment="policy",
        resamples=200,
        permutations=100,
        seed=19,
    )

    assert task_level["difference"].tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert task_level["matched_repeat_count"].tolist() == [2, 2, 2]
    assert result.estimate == pytest.approx(2.0)
    assert result.repository_count == 3
    assert result.task_count == 3
    assert result.matched_repeat_count == 6
    assert result.permutations == 8
    assert result.p_value == pytest.approx(0.25)


def test_paired_comparison_rejects_unmatched_or_duplicate_repeats() -> None:
    frame = _paired_fixture()
    unmatched = frame.drop(frame.index[-1])
    with pytest.raises(ValueError, match="every task/seed"):
        aggregate_repeated_seed_pairs(unmatched, baseline="control", treatment="policy")
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_repeated_seed_pairs(
            pd.concat([frame, frame.iloc[[0]]], ignore_index=True),
            baseline="control",
            treatment="policy",
        )


def test_cliffs_delta_handles_ties_and_direction() -> None:
    result = cliffs_delta([2.0, 3.0], [1.0, 2.0])
    reverse = cliffs_delta([1.0, 2.0], [2.0, 3.0])

    assert result.delta == pytest.approx(0.75)
    assert result.magnitude == "large"
    assert reverse.delta == pytest.approx(-0.75)


def test_delong_comparison_matches_known_auc_values_and_identical_case() -> None:
    outcomes = [0, 0, 0, 1, 1, 1]
    first = [0.1, 0.4, 0.35, 0.8, 0.7, 0.9]
    second = [0.2, 0.6, 0.3, 0.7, 0.65, 0.5]
    result = delong_roc_comparison(outcomes, first, second)
    identical = delong_roc_comparison(outcomes, first, first)

    assert result.auc_first == pytest.approx(1.0)
    assert result.auc_second == pytest.approx(8 / 9)
    assert result.difference == pytest.approx(1 / 9)
    assert 0.0 <= result.p_value <= 1.0
    assert identical.difference == pytest.approx(0.0)
    assert identical.p_value == pytest.approx(1.0)
    with pytest.raises(ValueError, match="binary"):
        delong_roc_comparison([0, 0.5, 1, 1], [0.1, 0.2, 0.8, 0.9], [0.2, 0.3, 0.7, 0.8])


def test_calibration_intervals_are_repository_grouped_and_reproducible() -> None:
    rows: list[dict[str, object]] = []
    for repository, shift in (("a", 0.00), ("b", 0.03), ("c", -0.03)):
        rows.extend(
            [
                {"repository": repository, "outcome": 0, "probability": 0.15 + shift},
                {"repository": repository, "outcome": 0, "probability": 0.35 + shift},
                {"repository": repository, "outcome": 1, "probability": 0.65 + shift},
                {"repository": repository, "outcome": 1, "probability": 0.85 + shift},
            ]
        )
    frame = pd.DataFrame(rows)
    first = calibration_confidence_intervals(
        frame, metrics=("brier", "ece"), bins=4, resamples=100, seed=23
    )
    second = calibration_confidence_intervals(
        frame, metrics=("brier", "ece"), bins=4, resamples=100, seed=23
    )

    assert first == second
    assert set(first) == {"brier", "ece"}
    assert all(interval.cluster_count == 3 for interval in first.values())
    assert all(interval.lower <= interval.estimate <= interval.upper for interval in first.values())


def test_calibration_intervals_include_intercept_and_slope_when_estimable() -> None:
    rows: list[dict[str, object]] = []
    for repository, shift in (("a", 0.00), ("b", 0.03), ("c", -0.03)):
        for outcome, probability in ((0, 0.2), (0, 0.8), (1, 0.4), (1, 0.7)):
            rows.append(
                {
                    "repository": repository,
                    "outcome": outcome,
                    "probability": probability + shift,
                }
            )
    intervals = calibration_confidence_intervals(pd.DataFrame(rows), resamples=50, seed=31)

    assert set(intervals) == {
        "brier",
        "ece",
        "calibration_intercept",
        "calibration_slope",
    }
    assert all(np.isfinite(interval.estimate) for interval in intervals.values())


def test_repeated_prediction_calibration_uses_one_row_per_task() -> None:
    frame = pd.DataFrame(
        [
            {"repository": "a", "task_id": "a0", "outcome": 0, "probability": 0.2},
            {"repository": "a", "task_id": "a0", "outcome": 0, "probability": 0.4},
            {"repository": "a", "task_id": "a1", "outcome": 1, "probability": 0.6},
            {"repository": "b", "task_id": "b0", "outcome": 0, "probability": 0.3},
            {"repository": "b", "task_id": "b1", "outcome": 1, "probability": 0.7},
        ]
    )
    collapsed = aggregate_repeated_predictions(frame)
    intervals = calibration_confidence_intervals(
        frame, task="task_id", metrics=("brier",), resamples=40, seed=5
    )

    assert len(collapsed) == 4
    assert collapsed.loc[collapsed["task_id"] == "a0", "probability"].item() == pytest.approx(0.3)
    assert collapsed.loc[collapsed["task_id"] == "a0", "repeat_count"].item() == 2
    assert intervals["brier"].cluster_count == 2


def _registry_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "RQ": "RQ1",
                "endpoint": "auroc",
                "comparison": "a-vs-b",
                "test": "DeLong",
                "effect_size": 0.1,
                "raw_p": 0.01,
                "adjusted_p": "",
                "ci_low": 0.01,
                "ci_high": 0.2,
                "analysis_commit": "abc123",
                "protocol_id": "protocol-v1",
            },
            {
                "RQ": "RQ1",
                "endpoint": "brier",
                "comparison": "a-vs-b",
                "test": "paired-sign-flip",
                "effect_size": -0.02,
                "raw_p": 0.04,
                "adjusted_p": "",
                "ci_low": -0.04,
                "ci_high": -0.01,
                "analysis_commit": "abc123",
                "protocol_id": "protocol-v1",
            },
        ],
        columns=MULTIPLE_TESTING_COLUMNS,
    )


def test_registry_schema_holm_families_and_writer(tmp_path: Path) -> None:
    output = tmp_path / "registry.csv"
    corrected = apply_holm_to_registry(_registry_frame())
    validate_multiple_testing_registry(corrected, allow_pending=False)
    write_multiple_testing_registry(corrected, output)
    loaded = pd.read_csv(output)

    assert corrected["adjusted_p"].tolist() == pytest.approx([0.02, 0.04])
    assert tuple(loaded.columns) == MULTIPLE_TESTING_COLUMNS


def test_sensitivity_registry_rejects_unknown_status() -> None:
    registry = pd.DataFrame(
        [
            [
                "RQ1",
                "exclude-l2",
                "auroc",
                "all",
                "exclude-l2",
                "always",
                "UNKNOWN",
                "",
                "",
                "protocol-v1",
            ]
        ],
        columns=SENSITIVITY_ANALYSIS_COLUMNS,
    )
    with pytest.raises(ValueError, match="status"):
        validate_sensitivity_analysis_registry(registry)


def test_repository_registries_are_schema_only_and_contain_no_fixture_results() -> None:
    root = Path(__file__).parents[1]
    multiple = pd.read_csv(root / "results/statistical_tests/multiple_testing_registry.csv")
    sensitivity = pd.read_csv(root / "results/statistical_tests/sensitivity_analysis_registry.csv")

    assert tuple(multiple.columns) == MULTIPLE_TESTING_COLUMNS
    assert tuple(sensitivity.columns) == SENSITIVITY_ANALYSIS_COLUMNS
    assert multiple.empty
    assert sensitivity.empty
