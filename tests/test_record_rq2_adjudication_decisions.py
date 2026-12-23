import pytest

from scripts.record_rq2_adjudication_decisions import validate_and_build


def _queue() -> list[dict[str, str]]:
    return [
        {
            "packet_id": "RQ2-PKT-0001",
            "reviewer_a_primary": "retrieval",
            "reviewer_b_primary": "execution",
        }
    ]


def test_builds_separate_locked_human_record() -> None:
    records = validate_and_build(
        [
            {
                "packet_id": "RQ2-PKT-0001",
                "adjudicated_label": "retrieval",
                "confidence": "HIGH",
                "rationale": "The cited events are dominated by localization attempts.",
                "adjudicator_id": "human-adjudicator",
            }
        ],
        _queue(),
        [],
        reviewed_at_utc="2026-09-13T00:00:00+00:00",
        queue_sha256="a" * 64,
    )

    assert records[0]["label_locked"] is True
    assert records[0]["recommendation_exposed"] is False
    assert records[0]["reviewer_ledgers_modified"] is False


def test_rejects_duplicate_or_already_locked_packet() -> None:
    decision = {
        "packet_id": "RQ2-PKT-0001",
        "adjudicated_label": "retrieval",
        "confidence": "HIGH",
        "rationale": "Evidence rationale.",
        "adjudicator_id": "human-adjudicator",
    }
    with pytest.raises(ValueError, match="duplicate"):
        validate_and_build(
            [decision, decision],
            _queue(),
            [],
            reviewed_at_utc="2026-09-13T00:00:00+00:00",
            queue_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="already adjudicated"):
        validate_and_build(
            [decision],
            _queue(),
            [{"packet_id": "RQ2-PKT-0001"}],
            reviewed_at_utc="2026-09-13T00:00:00+00:00",
            queue_sha256="a" * 64,
        )
