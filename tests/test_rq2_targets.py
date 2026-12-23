from __future__ import annotations

import pytest

from scripts.validate_rq2_stage_targets import packet_ids_from_manifest
from tracecalib.analysis.rq2_targets import target_contract, validate_locked_targets


def _row() -> dict[str, object]:
    return {
        "packet_id": "rq2-packet-001",
        "primary_stage": "retrieval",
        "secondary_stages": ["planning"],
        "evidence_event_ids": ["E0002", "E0004"],
        "rationale": "Retrieval omitted the required implementation file.",
        "reviewer_id": "reviewer-a",
        "reviewed_at_utc": "2026-09-05T12:00:00Z",
        "label_locked": True,
    }


def test_contract_does_not_treat_observed_stage_or_condition_as_truth() -> None:
    contract = target_contract()
    assert "never copied" in contract["controlled_condition_rule"]
    assert "never copied" in contract["event_stage_rule"]
    assert contract["reviewer_a_mode"] == "ai_assisted_human_review"
    assert contract["reviewer_a_unaided_independence_claim_permitted"] is False
    assert contract["reviewer_b_ai_suggestions_before_lock"] is False


def test_locked_target_contract_accepts_blinded_human_label() -> None:
    assert validate_locked_targets([_row()], allowed_packet_ids={"rq2-packet-001"}) == [
        _row()
    ]


@pytest.mark.parametrize("field", ["condition", "resolved", "ai_recommendation", "run_id"])
def test_locked_target_contract_rejects_unblinded_fields(field: str) -> None:
    row = _row()
    row[field] = "leak"
    with pytest.raises(ValueError, match="contains blinded fields"):
        validate_locked_targets([row])


def test_locked_target_contract_requires_genuine_lock_and_evidence() -> None:
    row = _row()
    row["label_locked"] = False
    with pytest.raises(ValueError, match="not locked"):
        validate_locked_targets([row])
    row = _row()
    row["evidence_event_ids"] = []
    with pytest.raises(ValueError, match="at least one evidence_event_id"):
        validate_locked_targets([row])


@pytest.mark.parametrize("key", ["packets", "records"])
def test_packet_manifest_layouts_are_supported(key: str) -> None:
    assert packet_ids_from_manifest({key: [{"packet_id": "rq2-packet-001"}]}) == {
        "rq2-packet-001"
    }


def test_packet_manifest_requires_supported_list() -> None:
    with pytest.raises(ValueError, match="must contain"):
        packet_ids_from_manifest({"packet_count": 1})


def test_ai_assisted_label_requires_explicit_provenance() -> None:
    row = _row()
    row["annotation_provenance"] = "ai_assisted_human_reviewed"
    with pytest.raises(ValueError, match="ai_assistance_before_lock"):
        validate_locked_targets([row])
    row["ai_assistance_before_lock"] = True
    with pytest.raises(ValueError, match="ai_assistance_provenance"):
        validate_locked_targets([row])
    row["ai_assistance_provenance"] = "Human approved a label after AI-assisted review."
    assert validate_locked_targets([row]) == [row]
