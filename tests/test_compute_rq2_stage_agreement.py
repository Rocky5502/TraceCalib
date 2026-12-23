from __future__ import annotations

import pytest

from scripts.compute_rq2_stage_agreement import compute_agreement


def _row(
    packet: int,
    label: str,
    *,
    reviewer: str,
    secondary: list[str] | None = None,
) -> dict[str, object]:
    is_a = reviewer == "A"
    value: dict[str, object] = {
        "packet_id": f"RQ2-PKT-{packet:04d}",
        "primary_stage": label,
        "secondary_stages": secondary or [],
        "evidence_event_ids": [f"RQ2-PKT-{packet:04d}-E001"],
        "reviewer_id": "Reviewer Alpha" if is_a else "Reviewer Beta",
        "reviewed_at_utc": "2026-09-09T00:00:00Z",
        "label_locked": True,
        "immutable_after_lock": True,
        "annotation_provenance": (
            "ai_assisted_human_reviewed" if is_a else "independent_human_reviewed"
        ),
        "confidence": "high",
    }
    if is_a:
        value["reviewer_b_label_accessed"] = False
    else:
        value["ai_assistance_before_lock"] = False
        value["reviewer_a_label_accessed"] = False
    return value


def test_complete_agreement_and_disagreement_only_queue() -> None:
    reviewer_a = [_row(1, "retrieval", reviewer="A"), _row(2, "planning", reviewer="A")]
    reviewer_b = [_row(1, "retrieval", reviewer="B"), _row(2, "generation", reviewer="B")]

    report, per_category, matrix, queue = compute_agreement(
        reviewer_a, reviewer_b, expected_count=2, bootstrap_samples=200, bootstrap_seed=9
    )

    assert report["status"] == "PASS_COMPLETE_PRE_ADJUDICATION_AGREEMENT"
    assert report["primary_raw_agreement"] == 0.5
    assert report["disagreement_count"] == 1
    assert report["confidence_analysis"]["confidence_weighted_raw_agreement"] == 0.5
    assert len(per_category) == 8
    assert sum(row["count"] for row in matrix) == 2
    assert [row["packet_id"] for row in queue] == ["RQ2-PKT-0002"]
    assert queue[0]["adjudicated_primary"] == ""
    assert queue[0]["label_locked"] is False


def test_incomplete_review_is_rejected() -> None:
    with pytest.raises(ValueError, match="exactly 2 locked rows"):
        compute_agreement(
            [_row(1, "retrieval", reviewer="A")],
            [_row(1, "retrieval", reviewer="B")],
            expected_count=2,
        )


def test_reviewer_b_ai_exposure_is_rejected() -> None:
    reviewer_a = [_row(1, "retrieval", reviewer="A")]
    reviewer_b = [_row(1, "retrieval", reviewer="B")]
    reviewer_b[0]["ai_assistance_before_lock"] = True
    with pytest.raises(ValueError, match="must not receive AI recommendations"):
        compute_agreement(reviewer_a, reviewer_b, expected_count=1)


def test_same_human_in_both_arms_is_rejected() -> None:
    reviewer_a = [_row(1, "retrieval", reviewer="A")]
    reviewer_b = [_row(1, "retrieval", reviewer="B")]
    reviewer_b[0]["reviewer_id"] = reviewer_a[0]["reviewer_id"]
    with pytest.raises(ValueError, match="genuinely different"):
        compute_agreement(reviewer_a, reviewer_b, expected_count=1)


def test_impossible_unclear_secondary_combination_is_rejected() -> None:
    reviewer_a = [_row(1, "unclear_multi_causal", reviewer="A", secondary=["planning"])]
    reviewer_b = [_row(1, "unclear_multi_causal", reviewer="B")]
    with pytest.raises(ValueError, match="impossible label combination"):
        compute_agreement(reviewer_a, reviewer_b, expected_count=1)
