"""Compute governed RQ2 stage-label agreement after both reviewers lock.

The command is deliberately fail-closed.  It will not emit agreement statistics
unless both input files contain the complete, matching packet census and satisfy
the pre-adjudication provenance rules.  Reviewer A is the disclosed AI-assisted
human-review arm; Reviewer B must be a different, independent human who was not
shown Reviewer-A labels or AI recommendations before lock.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PRIMARY_LABELS = (
    "specification",
    "retrieval",
    "planning",
    "generation",
    "execution",
    "repair",
    "other",
    "unclear_multi_causal",
)
LABEL_SET = frozenset(PRIMARY_LABELS)
SCHEMA_VERSION = "rq2-stage-agreement-v1"
CONFIDENCE_WEIGHTS = {"low": 1, "medium": 2, "high": 3}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        rows.append(value)
    return rows


def _validate_rows(
    rows: list[dict[str, Any]], *, reviewer: str, expected_count: int
) -> dict[str, dict[str, Any]]:
    if len(rows) != expected_count:
        raise ValueError(
            f"Reviewer {reviewer} must have exactly {expected_count} locked rows; found {len(rows)}"
        )
    indexed: dict[str, dict[str, Any]] = {}
    reviewer_ids: set[str] = set()
    for row in rows:
        packet_id = str(row.get("packet_id", ""))
        if not packet_id.startswith("RQ2-PKT-") or packet_id in indexed:
            raise ValueError(f"Reviewer {reviewer}: invalid or duplicate packet {packet_id!r}")
        if row.get("label_locked") is not True or row.get("immutable_after_lock") is not True:
            raise ValueError(f"Reviewer {reviewer}: packet {packet_id} is not immutably locked")
        primary = str(row.get("primary_stage", ""))
        if primary not in LABEL_SET:
            raise ValueError(f"Reviewer {reviewer}: invalid primary label in {packet_id}")
        secondary = row.get("secondary_stages")
        if not isinstance(secondary, list):
            raise ValueError(f"Reviewer {reviewer}: secondary_stages must be a list in {packet_id}")
        if len(secondary) != len(set(secondary)) or any(
            label not in LABEL_SET for label in secondary
        ):
            raise ValueError(f"Reviewer {reviewer}: invalid secondary labels in {packet_id}")
        if primary in secondary or (primary == "unclear_multi_causal" and secondary):
            raise ValueError(f"Reviewer {reviewer}: impossible label combination in {packet_id}")
        reviewer_id = str(row.get("reviewer_id", "")).strip()
        if not reviewer_id or not str(row.get("reviewed_at_utc", "")).strip():
            raise ValueError(f"Reviewer {reviewer}: identity/timestamp missing in {packet_id}")
        if row.get("confidence") not in CONFIDENCE_WEIGHTS:
            raise ValueError(f"Reviewer {reviewer}: invalid confidence in {packet_id}")
        reviewer_ids.add(reviewer_id)
        indexed[packet_id] = row
    if len(reviewer_ids) != 1:
        raise ValueError(f"Reviewer {reviewer}: expected exactly one stable reviewer identity")

    if reviewer == "A":
        if any(row.get("annotation_provenance") != "ai_assisted_human_reviewed" for row in rows):
            raise ValueError("Reviewer A provenance must be ai_assisted_human_reviewed")
        if any(row.get("reviewer_b_label_accessed") is not False for row in rows):
            raise ValueError("Reviewer A rows must attest that Reviewer-B labels were not accessed")
    else:
        if any(row.get("annotation_provenance") != "independent_human_reviewed" for row in rows):
            raise ValueError("Reviewer B provenance must be independent_human_reviewed")
        if any(row.get("ai_assistance_before_lock") is not False for row in rows):
            raise ValueError("Reviewer B must not receive AI recommendations before label lock")
        if any(row.get("reviewer_a_label_accessed") is not False for row in rows):
            raise ValueError("Reviewer B must not access Reviewer-A labels before lock")
    return indexed


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [math.nan, math.nan]
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def _cohen_kappa(a: Iterable[str], b: Iterable[str]) -> float | None:
    pairs = list(zip(a, b, strict=True))
    if not pairs:
        return None
    observed = sum(left == right for left, right in pairs) / len(pairs)
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    labels = set(left_counts) | set(right_counts)
    expected = sum(
        (left_counts[label] / len(pairs)) * (right_counts[label] / len(pairs)) for label in labels
    )
    if math.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1 - expected)


def _bootstrap_kappa_ci(
    a: list[str], b: list[str], *, samples: int, seed: int
) -> list[float] | None:
    if samples <= 0 or len(a) < 2:
        return None
    generator = random.Random(seed)
    values: list[float] = []
    for _ in range(samples):
        indices = [generator.randrange(len(a)) for _ in a]
        value = _cohen_kappa([a[index] for index in indices], [b[index] for index in indices])
        if value is not None:
            values.append(value)
    if len(values) < max(100, samples // 2):
        return None
    values.sort()
    lower = values[int(0.025 * (len(values) - 1))]
    upper = values[int(0.975 * (len(values) - 1))]
    return [lower, upper]


def _binary_label_set(row: dict[str, Any]) -> set[str]:
    return {str(row["primary_stage"]), *(str(value) for value in row["secondary_stages"])}


def compute_agreement(
    reviewer_a: list[dict[str, Any]],
    reviewer_b: list[dict[str, Any]],
    *,
    expected_count: int,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20260825,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    indexed_a = _validate_rows(reviewer_a, reviewer="A", expected_count=expected_count)
    indexed_b = _validate_rows(reviewer_b, reviewer="B", expected_count=expected_count)
    if set(indexed_a) != set(indexed_b):
        raise ValueError("Reviewer A and B packet sets do not match")
    if {row["reviewer_id"] for row in reviewer_a} & {row["reviewer_id"] for row in reviewer_b}:
        raise ValueError("Reviewer A and Reviewer B must be genuinely different people")
    return summarize_agreement(
        indexed_a, indexed_b, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
    )


def summarize_agreement(
    indexed_a: dict[str, dict[str, Any]],
    indexed_b: dict[str, dict[str, Any]],
    *,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20260825,
    preserve_primary_role: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize two validated, paired ordered-label ledgers."""
    if not indexed_a or indexed_a.keys() != indexed_b.keys():
        raise ValueError("Expected a nonempty matching packet census")
    expected_count = len(indexed_a)
    packet_ids = sorted(indexed_a)
    labels_a = [str(indexed_a[packet]["primary_stage"]) for packet in packet_ids]
    labels_b = [str(indexed_b[packet]["primary_stage"]) for packet in packet_ids]
    exact = sum(a == b for a, b in zip(labels_a, labels_b, strict=True))
    primary_kappa = _cohen_kappa(labels_a, labels_b)
    per_category: list[dict[str, Any]] = []
    for category in PRIMARY_LABELS:
        binary_a = [
            "yes" if category in _binary_label_set(indexed_a[packet]) else "no"
            for packet in packet_ids
        ]
        binary_b = [
            "yes" if category in _binary_label_set(indexed_b[packet]) else "no"
            for packet in packet_ids
        ]
        agreements = sum(a == b for a, b in zip(binary_a, binary_b, strict=True))
        both_positive = sum(a == b == "yes" for a, b in zip(binary_a, binary_b, strict=True))
        a_positive = binary_a.count("yes")
        b_positive = binary_b.count("yes")
        positive_union = sum(
            a == "yes" or b == "yes" for a, b in zip(binary_a, binary_b, strict=True)
        )
        positive_denominator = a_positive + b_positive
        per_category.append(
            {
                "category": category,
                "agreement_count": agreements,
                "raw_agreement": agreements / expected_count,
                "raw_agreement_wilson_95_ci": _wilson_interval(agreements, expected_count),
                "reviewer_a_positive_count": a_positive,
                "reviewer_b_positive_count": b_positive,
                "both_positive_count": both_positive,
                "positive_specific_agreement": (
                    2 * both_positive / positive_denominator if positive_denominator else None
                ),
                "positive_jaccard": both_positive / positive_union if positive_union else None,
                "cohen_kappa": _cohen_kappa(binary_a, binary_b),
            }
        )

    confidence_pair_rows: list[dict[str, Any]] = []
    for confidence_a in ("high", "medium", "low"):
        for confidence_b in ("high", "medium", "low"):
            indices = [
                index
                for index, packet in enumerate(packet_ids)
                if indexed_a[packet]["confidence"] == confidence_a
                and indexed_b[packet]["confidence"] == confidence_b
            ]
            if not indices:
                continue
            subset_a = [labels_a[index] for index in indices]
            subset_b = [labels_b[index] for index in indices]
            matches = sum(a == b for a, b in zip(subset_a, subset_b, strict=True))
            confidence_pair_rows.append(
                {
                    "reviewer_a_confidence": confidence_a,
                    "reviewer_b_confidence": confidence_b,
                    "packet_count": len(indices),
                    "exact_agreement_count": matches,
                    "raw_agreement": matches / len(indices),
                    "cohen_kappa": _cohen_kappa(subset_a, subset_b),
                }
            )
    joint_confidence_weights = [
        min(
            CONFIDENCE_WEIGHTS[str(indexed_a[packet]["confidence"])],
            CONFIDENCE_WEIGHTS[str(indexed_b[packet]["confidence"])],
        )
        for packet in packet_ids
    ]
    confidence_weighted_agreement = sum(
        weight * (labels_a[index] == labels_b[index])
        for index, weight in enumerate(joint_confidence_weights)
    ) / sum(joint_confidence_weights)

    unclear_crosswalk = Counter()
    for packet in packet_ids:
        left = str(indexed_a[packet]["primary_stage"])
        right = str(indexed_b[packet]["primary_stage"])
        if left == "unclear_multi_causal" or right == "unclear_multi_causal":
            unclear_crosswalk[(left, right)] += 1
    unclear_crosswalk_rows = [
        {"reviewer_a_primary": left, "reviewer_b_primary": right, "count": count}
        for (left, right), count in sorted(unclear_crosswalk.items())
    ]

    matrix = Counter(zip(labels_a, labels_b, strict=True))
    matrix_rows = [
        {"reviewer_a_primary": left, "reviewer_b_primary": right, "count": matrix[(left, right)]}
        for left in PRIMARY_LABELS
        for right in PRIMARY_LABELS
    ]
    disagreements: list[dict[str, Any]] = []
    for packet in packet_ids:
        row_a = indexed_a[packet]
        row_b = indexed_b[packet]
        labels_equal = _binary_label_set(row_a) == _binary_label_set(row_b)
        if labels_equal and (
            not preserve_primary_role or row_a["primary_stage"] == row_b["primary_stage"]
        ):
            continue
        disagreements.append(
            {
                "schema_version": "rq2-stage-adjudication-candidate-v1",
                "packet_id": packet,
                "reviewer_a_primary": row_a["primary_stage"],
                "reviewer_a_secondary": row_a["secondary_stages"],
                "reviewer_a_evidence_event_ids": row_a["evidence_event_ids"],
                "reviewer_b_primary": row_b["primary_stage"],
                "reviewer_b_secondary": row_b["secondary_stages"],
                "reviewer_b_evidence_event_ids": row_b["evidence_event_ids"],
                "adjudicated_primary": "",
                "adjudicated_secondary": [],
                "adjudication_rationale": "",
                "adjudicator_id": "",
                "adjudicated_at_utc": "",
                "label_locked": False,
            }
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS_COMPLETE_PRE_ADJUDICATION_AGREEMENT",
        "comparison": (
            "AI-assisted Reviewer-A human labels versus independent blinded Reviewer-B human labels"
        ),
        "packet_count": expected_count,
        "primary_exact_agreement_count": exact,
        "primary_raw_agreement": exact / expected_count,
        "primary_raw_agreement_wilson_95_ci": _wilson_interval(exact, expected_count),
        "primary_cohen_kappa": primary_kappa,
        "primary_cohen_kappa_bootstrap_95_ci": _bootstrap_kappa_ci(
            labels_a, labels_b, samples=bootstrap_samples, seed=bootstrap_seed
        ),
        "bootstrap": {"samples": bootstrap_samples, "seed": bootstrap_seed},
        "confidence_analysis": {
            "confidence_pair_rows": confidence_pair_rows,
            "ordinal_weights": CONFIDENCE_WEIGHTS,
            "joint_case_weight_rule": "minimum of the two ordinal confidence weights",
            "confidence_weighted_raw_agreement": confidence_weighted_agreement,
            "interpretation": "descriptive sensitivity analysis; confidence is ordinal",
        },
        "unclear_multi_causal_analysis": {
            "reviewer_a_count": labels_a.count("unclear_multi_causal"),
            "reviewer_b_count": labels_b.count("unclear_multi_causal"),
            "both_count": sum(
                left == right == "unclear_multi_causal"
                for left, right in zip(labels_a, labels_b, strict=True)
            ),
            "crosswalk_rows": unclear_crosswalk_rows,
        },
        "per_category_rows": len(per_category),
        "disagreement_count": len(disagreements),
        "adjudication_performed": False,
    }
    return report, per_category, matrix_rows, disagreements


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot infer CSV columns for empty output: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-a", type=Path, required=True)
    parser.add_argument("--reviewer-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=127)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260825)
    args = parser.parse_args()

    rows_a = _read_jsonl(args.reviewer_a)
    rows_b = _read_jsonl(args.reviewer_b)
    report, per_category, matrix, disagreements = compute_agreement(
        rows_a,
        rows_b,
        expected_count=args.expected_count,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "per_category_agreement.csv", per_category)
    _write_csv(args.output_dir / "primary_disagreement_matrix.csv", matrix)
    _write_csv(
        args.output_dir / "confidence_stratified_agreement.csv",
        report["confidence_analysis"]["confidence_pair_rows"],
    )
    if report["unclear_multi_causal_analysis"]["crosswalk_rows"]:
        _write_csv(
            args.output_dir / "unclear_multi_causal_crosswalk.csv",
            report["unclear_multi_causal_analysis"]["crosswalk_rows"],
        )
    (args.output_dir / "adjudication_queue.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in disagreements),
        encoding="utf-8",
    )
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "reviewer_a_sha256": _sha256(args.reviewer_a),
        "reviewer_b_sha256": _sha256(args.reviewer_b),
        "expected_count": args.expected_count,
        "outputs_are_pre_adjudication": True,
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "agreement_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
