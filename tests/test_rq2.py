from __future__ import annotations

import pandas as pd
import pytest

from tracecalib.evaluation.rq2 import (
    PROBABILITY_COLUMNS,
    STAGE_LABELS,
    evaluate_stage_attribution,
)


def _row(
    run_id: str,
    true_stage: str,
    probabilities: dict[str, float],
    *,
    method: str = "tracecalib",
    domain: str = "held_out_repository",
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "repository": f"org/{run_id}",
        "checkpoint": 0.5,
        "method": method,
        "domain": domain,
        "true_stage": true_stage,
        **{f"prob_{stage}": probabilities.get(stage, 0.0) for stage in STAGE_LABELS},
    }


def test_evaluate_stage_attribution_reports_frozen_rq2_metrics() -> None:
    frame = pd.DataFrame(
        [
            _row("run-1", "specification", {"specification": 0.8, "planning": 0.2}),
            _row("run-2", "planning", {"planning": 0.6, "retrieval": 0.4}),
            _row("run-3", "retrieval", {"planning": 0.6, "retrieval": 0.4}),
        ]
    )

    result = evaluate_stage_attribution(frame, bins=2)

    summary = result.summary.iloc[0]
    assert summary["valid_n"] == 3
    assert summary["top1"] == pytest.approx(2 / 3)
    assert summary["top2"] == 1.0
    assert summary["macro_f1"] == pytest.approx((1.0 + 0.0 + 2 / 3) / len(STAGE_LABELS))
    assert 0.0 <= summary["stage_ece"] <= 1.0

    assert list(result.per_stage["stage"]) == list(STAGE_LABELS)
    retrieval = result.per_stage.set_index("stage").loc["retrieval"]
    assert retrieval["support"] == 1
    assert retrieval["recall"] == 0.0
    assert 0.0 <= retrieval["one_vs_rest_ece"] <= 1.0


def test_evaluate_stage_attribution_separates_method_domain_groups() -> None:
    rows = [
        _row("run-a", "repair", {"repair": 1.0}),
        _row(
            "run-b",
            "execution",
            {"execution": 1.0},
            method="scalar",
            domain="in_repository",
        ),
    ]

    result = evaluate_stage_attribution(pd.DataFrame(rows))

    assert len(result.summary) == 2
    assert set(zip(result.summary["method"], result.summary["domain"], strict=True)) == {
        ("tracecalib", "held_out_repository"),
        ("scalar", "in_repository"),
    }
    assert len(result.per_stage) == 2 * len(STAGE_LABELS)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: frame.drop(columns=[PROBABILITY_COLUMNS[0]]), "missing required"),
        (lambda frame: frame.assign(true_stage="unknown"), "unknown true_stage"),
        (lambda frame: frame.assign(prob_specification=1.2), r"lie in \[0, 1\]"),
        (lambda frame: frame.assign(prob_specification=0.7), "sum to 1"),
    ],
)
def test_evaluate_stage_attribution_rejects_invalid_contract(mutate, message: str) -> None:
    frame = pd.DataFrame([_row("run-1", "specification", {"specification": 1.0})])

    with pytest.raises(ValueError, match=message):
        evaluate_stage_attribution(mutate(frame))


def test_evaluate_stage_attribution_rejects_duplicate_prediction_keys() -> None:
    row = _row("run-1", "specification", {"specification": 1.0})

    with pytest.raises(ValueError, match="duplicate RQ2 prediction key"):
        evaluate_stage_attribution(pd.DataFrame([row, row]))
