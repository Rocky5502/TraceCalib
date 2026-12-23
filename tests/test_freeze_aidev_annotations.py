from __future__ import annotations

import pandas as pd
import pytest

from scripts.freeze_aidev_annotations import validate_and_freeze, validate_double_coded_bundle


def _actor() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "actor_login": "example-user",
                "manual_label": "human",
                "reviewer": "reviewer-1",
                "evidence_notes": "Public profile evidence checked.",
                "reviewed_at_utc": "2026-08-27T00:00:00Z",
            }
        ]
    )


def _annotation() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pr_id": "1",
                "split": "development",
                "agent": "agent",
                "specification": "true",
                "approach": "false",
                "implementation": "false",
                "testing": "false",
                "operational": "false",
                "none": "false",
                "unclear": "false",
                "primary_category": "specification",
                "confidence": "high",
                "evidence_event_ids": "10",
                "rationale": "Requirement remained unresolved.",
                "annotator": "annotator-1",
                "annotated_at_utc": "2026-08-27T00:00:00Z",
            }
        ]
    )


def _plan() -> dict:
    return {
        "actor_validation": {"sampled_accounts": 1},
        "annotation": {"rows": 1, "outcome_blinded": True},
    }


def test_valid_review_freezes_label_only_outputs() -> None:
    actor, annotation, summary = validate_and_freeze(_actor(), _annotation(), _plan())

    assert summary["status"] == "HUMAN_LABELS_FROZEN"
    assert actor.columns.tolist() == [
        "actor_id",
        "manual_label",
        "reviewer",
        "reviewed_at_utc",
    ]
    assert "title" not in annotation.columns
    assert bool(annotation.loc[0, "specification"]) is True


def test_blank_packets_are_rejected() -> None:
    actor = _actor()
    actor.loc[0, "manual_label"] = ""

    with pytest.raises(ValueError, match="missing/invalid labels"):
        validate_and_freeze(actor, _annotation(), _plan())


def test_historical_actor_spelling_is_accepted_without_editing_source() -> None:
    actor = _actor().assign(manual_label="automation/agent")
    frozen, _, _ = validate_and_freeze(actor, _annotation(), _plan())
    assert frozen.loc[0, "manual_label"] == "automation_or_agent"
    assert actor.loc[0, "manual_label"] == "automation/agent"


def test_none_cannot_cooccur_with_substantive_label() -> None:
    annotation = _annotation()
    annotation.loc[0, "none"] = "true"

    with pytest.raises(ValueError, match="exclusivity"):
        validate_and_freeze(_actor(), annotation, _plan())


def test_double_coded_validation_preserves_originals_and_agreement() -> None:
    development = _annotation()
    validation_a = _annotation().assign(pr_id="2", split="validation", annotator="annotator-a")
    validation_b = _annotation().assign(pr_id="2", split="validation", annotator="annotator-b")
    adjudication = _annotation().assign(pr_id="2", split="validation", annotator="adjudicator")
    plan = {
        "actor_validation": {"sampled_accounts": 1},
        "annotation": {
            "rows": 2,
            "development_rows": 1,
            "validation_rows": 1,
            "outcome_blinded": True,
        },
    }

    _, final, originals, summary = validate_double_coded_bundle(
        _actor(), development, validation_a, validation_b, adjudication, plan
    )

    assert len(final) == 2
    assert len(originals) == 2
    assert set(originals["annotation_round"]) == {"annotator_a", "annotator_b"}
    assert summary["validation_original_rows"] == 2
    assert summary["inter_annotator_agreement"]["specification"]["observed_agreement"] == 1.0


def test_double_coding_requires_distinct_annotators() -> None:
    development = _annotation()
    validation = _annotation().assign(pr_id="2", split="validation", annotator="same-annotator")
    adjudication = _annotation().assign(pr_id="2", split="validation", annotator="adjudicator")
    plan = {
        "actor_validation": {"sampled_accounts": 1},
        "annotation": {
            "rows": 2,
            "development_rows": 1,
            "validation_rows": 1,
            "outcome_blinded": True,
        },
    }

    with pytest.raises(ValueError, match="distinct annotators"):
        validate_double_coded_bundle(
            _actor(), development, validation, validation.copy(), adjudication, plan
        )
