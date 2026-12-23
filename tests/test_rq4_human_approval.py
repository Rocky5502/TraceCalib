from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tracecalib.rq4.approval import (
    CATEGORIES,
    agreement_report,
    build_approval_artifacts,
    generate_postlock_validation_recommendation,
    record_development_or_actor_decision,
    validate_category_labels,
)


def annotation_row(pr_id: str, split: str, body: str) -> dict[str, str]:
    row = {
        "pr_id": pr_id,
        "split": split,
        "agent": "test-agent",
        "title": "Example",
        "pr_body": "Outcome-blinded pull request text",
        "discussion_json": json.dumps(
            [
                {
                    "source": "review_body",
                    "event_id": 11,
                    "actor_id": "actor-hash",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "body": body,
                }
            ]
        ),
        "primary_category": "",
        "confidence": "",
        "evidence_event_ids": "",
        "rationale": "",
        "annotator": "",
        "annotated_at_utc": "",
    }
    row.update({category: "" for category in CATEGORIES})
    return row


def test_category_exclusivity_rejects_impossible_combinations() -> None:
    with pytest.raises(ValueError, match="none cannot"):
        validate_category_labels({"none": True, "testing": True})


def test_build_keeps_development_suggestions_separate_and_validation_blind(
    tmp_path: Path,
) -> None:
    actor = tmp_path / "actor.csv"
    annotations = tmp_path / "annotations.csv"
    codebook = tmp_path / "codebook.md"
    output = tmp_path / "assistance"
    pd.DataFrame(
        [
            {
                "actor_login": "person",
                "automation_name_flag": "False",
                "manual_label": "",
                "reviewer": "",
                "evidence_notes": "",
                "reviewed_at_utc": "",
            }
        ]
    ).to_csv(actor, index=False)
    pd.DataFrame(
        [
            annotation_row("1", "development", "nice, thanks"),
            annotation_row("2", "validation", "Tests might be missing"),
        ]
    ).to_csv(annotations, index=False)
    codebook.write_text("complete codebook fixture", encoding="utf-8")

    manifest = build_approval_artifacts(actor, annotations, output, codebook)
    suggestion = pd.read_csv(
        output / "development_ai_suggestions.csv", dtype=str, keep_default_na=False
    ).iloc[0]
    recommendation = json.loads(suggestion["ai_recommendation"])
    validation = json.loads(
        (output / "validation_a_neutral_packets.json").read_text(encoding="utf-8")
    )[0]
    source = pd.read_csv(annotations, dtype=str, keep_default_na=False)

    assert manifest["invariants"]["validation_prelock_ai_recommendations"] is False
    assert recommendation["labels"]["none"] is True
    assert source.loc[source["pr_id"].eq("1"), "annotated_at_utc"].iloc[0] == ""
    assert "ai_recommendation" not in validation
    assert validation["ai_recommendation_visible"] is False
    assert validation["other_reviewer_label_visible"] is False


def test_approval_writes_human_fields_and_preserves_ai_audit(tmp_path: Path) -> None:
    output = tmp_path / "assistance"
    output.mkdir()
    actor = tmp_path / "actor.csv"
    development = tmp_path / "development.csv"
    pd.DataFrame(
        [
            {
                "row_id": "DEV-0001",
                "case_type": "development",
                "source_key": "1",
                "ai_recommendation": json.dumps(
                    {
                        "labels": {category: category == "none" for category in CATEGORIES},
                        "primary_category": "none",
                    }
                ),
                "ai_confidence": "high",
                "ai_rationale": "Routine praise is not substantive evidence.",
                "evidence_event_ids": "11",
            }
        ]
    ).to_csv(output / "development_ai_suggestions.csv", index=False)
    pd.DataFrame([annotation_row("1", "development", "nice")]).to_csv(development, index=False)
    pd.DataFrame(
        columns=["actor_login", "manual_label", "reviewer", "evidence_notes", "reviewed_at_utc"]
    ).to_csv(actor, index=False)

    record = record_development_or_actor_decision(
        "DEV-0001", "approve", "Human A", output, actor, development
    )
    final = pd.read_csv(development, dtype=str, keep_default_na=False).iloc[0]
    audit = json.loads((output / "human_approval_audit.jsonl").read_text(encoding="utf-8"))

    assert final["none"] == "true"
    assert final["annotator"] == "Human A"
    assert final["annotated_at_utc"]
    assert record["human_decision"] == "APPROVE"
    assert audit["ai_recommendation"] != ""
    assert audit["human_final_label"] != ""


def test_postlock_ai_analysis_refuses_unlocked_validation(tmp_path: Path) -> None:
    official = tmp_path / "validation.csv"
    source = tmp_path / "source.csv"
    pd.DataFrame([annotation_row("2", "validation", "Tests might be missing")]).to_csv(
        official, index=False
    )
    pd.DataFrame([annotation_row("2", "validation", "Tests might be missing")]).to_csv(
        source, index=False
    )
    with pytest.raises(ValueError, match="locked human label"):
        generate_postlock_validation_recommendation(
            "2", "A", official, source, tmp_path / "assistance"
        )


def test_agreement_report_includes_kappa_matrix_and_ci() -> None:
    rows_a = []
    rows_b = []
    for index in range(4):
        left = annotation_row(str(index), "validation", "x")
        right = annotation_row(str(index), "validation", "x")
        for category in CATEGORIES:
            left[category] = "false"
            right[category] = "false"
        left["none"] = "true"
        right["none"] = "true" if index != 3 else "false"
        right["testing"] = "false" if index != 3 else "true"
        left["annotated_at_utc"] = "2026-01-01T00:00:00+00:00"
        right["annotated_at_utc"] = "2026-01-02T00:00:00+00:00"
        rows_a.append(left)
        rows_b.append(right)
    report = agreement_report(pd.DataFrame(rows_a), pd.DataFrame(rows_b))
    assert report["exact_multilabel_raw_agreement"] == 0.75
    assert report["per_category"]["none"]["cohen_kappa"] == 0.0
    assert report["per_category"]["testing"]["disagreement_matrix"]["a_false_b_true"] == 1
    assert len(report["per_category"]["testing"]["raw_agreement_95ci"]) == 2
