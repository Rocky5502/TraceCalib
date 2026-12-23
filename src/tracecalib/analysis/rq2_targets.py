"""Leakage-safe contract validation for human RQ2 stage targets."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from tracecalib.instrumentation.schema import Stage

PRIMARY_LABELS = frozenset({*(stage.value for stage in Stage), "unclear_multi_causal"})
BLINDED_LABEL_FORBIDDEN_FIELDS = frozenset(
    {
        "ai_recommendation",
        "agent_id",
        "condition",
        "gold_patch",
        "model_id",
        "prediction",
        "resolved",
        "run_id",
        "test_patch",
    }
)
REQUIRED_FIELDS = frozenset(
    {
        "packet_id",
        "primary_stage",
        "secondary_stages",
        "evidence_event_ids",
        "rationale",
        "reviewer_id",
        "reviewed_at_utc",
        "label_locked",
    }
)


def target_contract() -> dict[str, Any]:
    """Return the minimal target and blinding contract for RQ2 annotation."""
    return {
        "schema_version": "rq2-stage-target-v1",
        "unit": "one unresolved baseline trajectory",
        "construct": "dominant actionable stage contributing to terminal task failure",
        "primary_labels": sorted(PRIMARY_LABELS),
        "secondary_labels": [stage.value for stage in Stage],
        "resolved_trajectory_rule": "not in the stage-attribution target population",
        "controlled_condition_rule": "partial supervision only; never copied into true_stage",
        "event_stage_rule": "evidence location only; never copied into true_stage",
        "train_calibration_rule": (
            "Reviewer-A AI-assisted human labels and recommendation-blind independent Reviewer-B "
            "labels may be locked before fitting; fit on TRAIN and select thresholds/calibration "
            "on CALIBRATION only"
        ),
        "sealed_test_rule": (
            "generate and lock model predictions first; only then authorize failure-packet "
            "construction, governed human label lock, and evaluation"
        ),
        "blinded_label_forbidden_fields": sorted(BLINDED_LABEL_FORBIDDEN_FIELDS),
        "reviewer_a_mode": "ai_assisted_human_review",
        "reviewer_b_mode": "independent_recommendation_blind_human_review",
        "reviewer_a_unaided_independence_claim_permitted": False,
        "reviewer_b_ai_suggestions_before_lock": False,
    }


def _parse_utc(value: object) -> None:
    if not isinstance(value, str):
        raise ValueError("reviewed_at_utc must be an ISO-8601 UTC string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("reviewed_at_utc must be an ISO-8601 UTC string") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError("reviewed_at_utc must use UTC")


def validate_locked_targets(
    rows: Iterable[dict[str, Any]], *, allowed_packet_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    """Validate locked human labels without accepting run/outcome/model metadata."""
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, row in enumerate(rows, start=1):
        missing = REQUIRED_FIELDS.difference(row)
        if missing:
            raise ValueError(f"row {position} missing required fields: {sorted(missing)}")
        leaked = BLINDED_LABEL_FORBIDDEN_FIELDS.intersection(row)
        if leaked:
            raise ValueError(f"row {position} contains blinded fields: {sorted(leaked)}")

        packet_id = str(row["packet_id"])
        if not packet_id or packet_id in seen:
            raise ValueError(f"row {position} has an empty or duplicate packet_id")
        if allowed_packet_ids is not None and packet_id not in allowed_packet_ids:
            raise ValueError(f"row {position} references an unknown packet_id")
        seen.add(packet_id)

        primary = str(row["primary_stage"])
        if primary not in PRIMARY_LABELS:
            raise ValueError(f"row {position} has an invalid primary_stage: {primary}")
        secondary = row["secondary_stages"]
        if not isinstance(secondary, list) or len(secondary) != len(set(secondary)):
            raise ValueError(f"row {position} secondary_stages must be a unique list")
        invalid_secondary = set(map(str, secondary)).difference(
            stage.value for stage in Stage
        )
        if invalid_secondary:
            raise ValueError(
                f"row {position} has invalid secondary_stages: {sorted(invalid_secondary)}"
            )
        if primary in set(map(str, secondary)):
            raise ValueError(f"row {position} repeats primary_stage as a secondary stage")

        evidence = row["evidence_event_ids"]
        if not isinstance(evidence, list) or not evidence or any(not str(x) for x in evidence):
            raise ValueError(f"row {position} requires at least one evidence_event_id")
        if not str(row["rationale"]).strip():
            raise ValueError(f"row {position} requires a rationale")
        if not str(row["reviewer_id"]).strip():
            raise ValueError(f"row {position} requires a reviewer_id")
        if row["label_locked"] is not True:
            raise ValueError(f"row {position} is not locked")
        if row.get("annotation_provenance") == "ai_assisted_human_reviewed":
            if row.get("ai_assistance_before_lock") is not True:
                raise ValueError(
                    f"row {position} must record ai_assistance_before_lock for AI-assisted review"
                )
            if not str(row.get("ai_assistance_provenance", "")).strip():
                raise ValueError(
                    f"row {position} must record ai_assistance_provenance for AI-assisted review"
                )
        _parse_utc(row["reviewed_at_utc"])
        validated.append(dict(row))
    if not validated:
        raise ValueError("target file is empty")
    return validated
