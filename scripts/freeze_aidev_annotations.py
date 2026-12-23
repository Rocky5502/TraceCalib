from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ACTOR_LABELS = {"human", "automation_or_agent", "unclear"}
CATEGORIES = [
    "specification",
    "approach",
    "implementation",
    "testing",
    "operational",
    "none",
    "unclear",
]
SUBSTANTIVE = CATEGORIES[:5]
CONFIDENCE = {"low", "medium", "high"}


def actor_hash(login: str) -> str:
    return hashlib.sha256(f"aidev-actor-v1:{login.casefold()}".encode()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _present(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("")


def _normalize_bool(value: object) -> bool:
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid Boolean label: {value!r}")


def validate_and_freeze(
    actor: pd.DataFrame,
    annotations: pd.DataFrame,
    plan: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    required_actor = {
        "actor_login",
        "manual_label",
        "reviewer",
        "evidence_notes",
        "reviewed_at_utc",
    }
    missing_actor = required_actor - set(actor.columns)
    if missing_actor:
        raise ValueError(f"Actor packet missing columns: {sorted(missing_actor)}")
    if len(actor) != int(plan["actor_validation"]["sampled_accounts"]):
        raise ValueError("Actor packet row count does not match the frozen plan")
    if actor["actor_login"].duplicated().any():
        raise ValueError("Actor packet contains duplicate actor_login rows")
    actor_labels = (
        actor["manual_label"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .replace({"automation/agent": "automation_or_agent"})
    )
    invalid_actor = ~actor_labels.isin(ACTOR_LABELS)
    if invalid_actor.any():
        raise ValueError(f"Actor packet has {int(invalid_actor.sum())} missing/invalid labels")
    for column in ("reviewer", "evidence_notes", "reviewed_at_utc"):
        missing = int((~_present(actor[column])).sum())
        if missing:
            raise ValueError(f"Actor packet has {missing} blank {column} values")

    required_annotation = {
        "pr_id",
        "split",
        "agent",
        *CATEGORIES,
        "primary_category",
        "confidence",
        "evidence_event_ids",
        "rationale",
        "annotator",
        "annotated_at_utc",
    }
    missing_annotation = required_annotation - set(annotations.columns)
    if missing_annotation:
        raise ValueError(f"Annotation packet missing columns: {sorted(missing_annotation)}")
    if len(annotations) != int(plan["annotation"]["rows"]):
        raise ValueError("Annotation row count does not match the frozen plan")
    if annotations["pr_id"].duplicated().any():
        raise ValueError("Annotation packet contains duplicate pr_id rows")

    labels = pd.DataFrame(
        {category: annotations[category].map(_normalize_bool) for category in CATEGORIES}
    )
    substantive_count = labels[SUBSTANTIVE].sum(axis=1)
    invalid_none = labels["none"] & (substantive_count.gt(0) | labels["unclear"])
    invalid_unclear = labels["unclear"] & substantive_count.gt(0)
    empty = labels.sum(axis=1).eq(0)
    if invalid_none.any() or invalid_unclear.any() or empty.any():
        raise ValueError(
            "Annotation category exclusivity failed: "
            f"none={int(invalid_none.sum())}, unclear={int(invalid_unclear.sum())}, "
            f"empty={int(empty.sum())}"
        )

    confidence = annotations["confidence"].fillna("").astype(str).str.strip().str.casefold()
    invalid_confidence = ~confidence.isin(CONFIDENCE)
    if invalid_confidence.any():
        raise ValueError(
            f"Annotation packet has {int(invalid_confidence.sum())} invalid confidence values"
        )
    for column in ("rationale", "annotator", "annotated_at_utc"):
        missing = int((~_present(annotations[column])).sum())
        if missing:
            raise ValueError(f"Annotation packet has {missing} blank {column} values")

    primary = annotations["primary_category"].fillna("").astype(str).str.strip().str.casefold()
    invalid_primary = ~primary.isin({"", *CATEGORIES})
    for category in CATEGORIES:
        invalid_primary |= primary.eq(category) & ~labels[category]
    if invalid_primary.any():
        raise ValueError(
            f"Annotation packet has {int(invalid_primary.sum())} invalid primary categories"
        )
    evidence_required = substantive_count.gt(0) | labels["unclear"]
    missing_evidence = evidence_required & ~_present(annotations["evidence_event_ids"])
    if missing_evidence.any():
        raise ValueError(
            f"Annotation packet has {int(missing_evidence.sum())} positive rows without evidence"
        )

    actor_public = pd.DataFrame(
        {
            "actor_id": actor["actor_login"].astype(str).map(actor_hash),
            "manual_label": actor_labels,
            "reviewer": actor["reviewer"].astype(str).str.strip(),
            "reviewed_at_utc": actor["reviewed_at_utc"].astype(str).str.strip(),
        }
    )
    annotation_public = annotations[
        [
            "pr_id",
            "split",
            "agent",
            "primary_category",
            "confidence",
            "evidence_event_ids",
            "annotator",
            "annotated_at_utc",
        ]
    ].copy()
    for category in CATEGORIES:
        annotation_public[category] = labels[category]
    annotation_public = annotation_public[
        [
            "pr_id",
            "split",
            "agent",
            *CATEGORIES,
            "primary_category",
            "confidence",
            "evidence_event_ids",
            "annotator",
            "annotated_at_utc",
        ]
    ]
    if "annotation_provenance" in annotations:
        annotation_public["annotation_provenance"] = annotations["annotation_provenance"].fillna("")
    summary = {
        "schema_version": 1,
        "status": "HUMAN_LABELS_FROZEN",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "actor_rows": int(len(actor_public)),
        "annotation_rows": int(len(annotation_public)),
        "development_rows": int(annotation_public["split"].eq("development").sum()),
        "validation_rows": int(annotation_public["split"].eq("validation").sum()),
        "outcome_blinded": bool(plan["annotation"]["outcome_blinded"]),
        "private_text_committed": False,
    }
    return actor_public, annotation_public, summary


def _agreement(
    validation_a: pd.DataFrame, validation_b: pd.DataFrame
) -> dict[str, dict[str, float | None]]:
    a = validation_a.set_index("pr_id")
    b = validation_b.set_index("pr_id").loc[a.index]
    result: dict[str, dict[str, float | None]] = {}
    for category in CATEGORIES:
        left = a[category].astype(bool)
        right = b[category].astype(bool)
        observed = float(left.eq(right).mean())
        left_rate = float(left.mean())
        right_rate = float(right.mean())
        expected = left_rate * right_rate + (1 - left_rate) * (1 - right_rate)
        kappa = None if expected == 1 else float((observed - expected) / (1 - expected))
        result[category] = {"observed_agreement": observed, "cohen_kappa": kappa}
    return result


def validate_double_coded_bundle(
    actor: pd.DataFrame,
    development: pd.DataFrame,
    validation_a: pd.DataFrame,
    validation_b: pd.DataFrame,
    adjudication: pd.DataFrame,
    plan: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    annotation_plan = plan["annotation"]
    development_rows = int(annotation_plan["development_rows"])
    validation_rows = int(annotation_plan["validation_rows"])
    for name, frame, expected_split, expected_rows in (
        ("development", development, "development", development_rows),
        ("validation A", validation_a, "validation", validation_rows),
        ("validation B", validation_b, "validation", validation_rows),
        ("adjudication", adjudication, "validation", validation_rows),
    ):
        if len(frame) != expected_rows:
            raise ValueError(f"{name} row count does not match the frozen plan")
        if not frame["split"].astype(str).eq(expected_split).all():
            raise ValueError(f"{name} contains an invalid split")

    validation_ids = set(validation_a["pr_id"].astype(str))
    if validation_ids != set(validation_b["pr_id"].astype(str)) or validation_ids != set(
        adjudication["pr_id"].astype(str)
    ):
        raise ValueError("Validation annotator and adjudication PR ids do not match")
    if validation_ids & set(development["pr_id"].astype(str)):
        raise ValueError("Development and validation PR ids overlap")

    final_annotations = pd.concat([development, adjudication], ignore_index=True)
    final_plan = copy.deepcopy(plan)
    final_plan["annotation"]["rows"] = development_rows + validation_rows
    actor_public, final_public, summary = validate_and_freeze(actor, final_annotations, final_plan)
    validation_plan = copy.deepcopy(plan)
    validation_plan["annotation"]["rows"] = validation_rows
    _, public_a, _ = validate_and_freeze(actor, validation_a, validation_plan)
    _, public_b, _ = validate_and_freeze(actor, validation_b, validation_plan)

    left_annotators = validation_a.set_index("pr_id")["annotator"].astype(str).str.strip()
    right_annotators = (
        validation_b.set_index("pr_id")
        .loc[left_annotators.index, "annotator"]
        .astype(str)
        .str.strip()
    )
    if left_annotators.eq(right_annotators).any():
        raise ValueError("Validation rows must be independently coded by distinct annotators")

    public_a.insert(3, "annotation_round", "annotator_a")
    public_b.insert(3, "annotation_round", "annotator_b")
    originals = pd.concat([public_a, public_b], ignore_index=True)
    summary["validation_original_rows"] = int(len(originals))
    summary["validation_adjudication_rows"] = validation_rows
    if "annotation_provenance" in adjudication:
        provenance = adjudication["annotation_provenance"]
        summary["validation_human_adjudicated_rows"] = int(provenance.eq("human_adjudicated").sum())
        summary["validation_human_pair_agreement_rows"] = int(
            provenance.eq("human_pair_agreement").sum()
        )
    summary["inter_annotator_agreement"] = _agreement(public_a, public_b)
    return actor_public, final_public, originals, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate private AIDev human review and freeze label-only artifacts."
    )
    parser.add_argument(
        "--actor", type=Path, default=Path("artifacts/private/aidev_actor_validation_packet.csv")
    )
    parser.add_argument(
        "--development",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_development_annotations.csv"),
    )
    parser.add_argument(
        "--validation-a",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_validation_annotator_a.csv"),
    )
    parser.add_argument(
        "--validation-b",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_validation_annotator_b.csv"),
    )
    parser.add_argument(
        "--adjudication",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_validation_adjudication.csv"),
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("artifacts/frozen/aidev_review_packet_plan.json"),
    )
    parser.add_argument(
        "--actor-out",
        type=Path,
        default=Path("artifacts/frozen/aidev_actor_validation_labels.csv"),
    )
    parser.add_argument(
        "--annotation-out",
        type=Path,
        default=Path("artifacts/frozen/aidev_rq4_annotations.csv"),
    )
    parser.add_argument(
        "--validation-originals-out",
        type=Path,
        default=Path("artifacts/frozen/aidev_rq4_validation_annotations.csv"),
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("artifacts/frozen/aidev_annotation_manifest.json"),
    )
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    try:
        actor_public, annotation_public, validation_originals, summary = (
            validate_double_coded_bundle(
                pd.read_csv(args.actor, dtype=str, keep_default_na=False),
                pd.read_csv(args.development, dtype=str, keep_default_na=False),
                pd.read_csv(args.validation_a, dtype=str, keep_default_na=False),
                pd.read_csv(args.validation_b, dtype=str, keep_default_na=False),
                pd.read_csv(args.adjudication, dtype=str, keep_default_na=False),
                plan,
            )
        )
    except ValueError as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc
    for path in (
        args.actor_out,
        args.annotation_out,
        args.validation_originals_out,
        args.manifest_out,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    actor_public.to_csv(args.actor_out, index=False)
    annotation_public.to_csv(args.annotation_out, index=False)
    validation_originals.to_csv(args.validation_originals_out, index=False)
    summary["inputs"] = {
        "private_actor_sha256": sha256(args.actor),
        "private_development_sha256": sha256(args.development),
        "private_validation_a_sha256": sha256(args.validation_a),
        "private_validation_b_sha256": sha256(args.validation_b),
        "private_adjudication_sha256": sha256(args.adjudication),
        "review_plan_sha256": sha256(args.plan),
    }
    summary["outputs"] = {
        "actor_labels": str(args.actor_out),
        "actor_labels_sha256": sha256(args.actor_out),
        "annotations": str(args.annotation_out),
        "annotations_sha256": sha256(args.annotation_out),
        "validation_originals": str(args.validation_originals_out),
        "validation_originals_sha256": sha256(args.validation_originals_out),
    }
    args.manifest_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(args.manifest_out)


if __name__ == "__main__":
    main()
