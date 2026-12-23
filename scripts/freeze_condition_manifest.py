from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.pilot.conditions import sha256_text


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze a fully human-reviewed condition manifest")
    parser.add_argument(
        "--candidate", type=Path, default=Path("artifacts/condition_manifest.candidate.json")
    )
    parser.add_argument(
        "--review", type=Path, default=Path("artifacts/private/condition_review.json")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/condition_manifest.json"))
    args = parser.parse_args()

    candidate = _load(args.candidate)
    review = _load(args.review)
    review_by_id = {row["instance_id"]: row for row in review.get("tasks", [])}
    candidate_ids = {row["instance_id"] for row in candidate.get("tasks", [])}
    if set(review_by_id) != candidate_ids:
        raise ValueError("Review packet task ids do not match the candidate manifest")

    reviewers: set[str] = set()
    now = datetime.now(UTC).isoformat()
    for entry in candidate["tasks"]:
        instance_id = entry["instance_id"]
        reviewed = review_by_id[instance_id]
        fields = reviewed.get("review_fields", {})
        reviewer = str(fields.get("reviewer") or "").strip()
        if fields.get("status") != "APPROVED" or fields.get("solvable") is not True or not reviewer:
            raise ValueError(f"{instance_id} lacks named, solvable human approval")
        original_hash = sha256_text(str(reviewed["original_problem_statement"]))
        if original_hash != entry["clean_problem_sha256"]:
            raise ValueError(f"Clean text hash mismatch for {instance_id}")
        if (
            sha256_text(str(reviewed["candidate_problem_statement"]))
            != entry["ambiguous_specification"]["transformed_problem_sha256"]
        ):
            raise ValueError(f"Candidate text hash mismatch for {instance_id}")
        entry["ambiguous_specification"]["human_validation"] = {
            "status": "APPROVED",
            "reviewer": reviewer,
            "reviewed_at_utc": str(fields.get("reviewed_at_utc") or now),
            "solvable": True,
            "notes": fields.get("notes"),
        }
        reviewers.add(reviewer)

    candidate["status"] = "HUMAN_VALIDATED_FROZEN"
    candidate["frozen_at_utc"] = now
    candidate["human_reviewers"] = sorted(reviewers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
