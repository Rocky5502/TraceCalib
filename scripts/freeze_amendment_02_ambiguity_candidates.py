"""Record genuine human solvability approvals and freeze Amendment 02 texts.

The script never generates or edits candidate issue text. It verifies the
already-present transformed text, hashes, and diffs before adding only human
validation metadata and immutable digest sidecars.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from scripts.generate_amendment_02_ambiguity_review import unified_diff
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from generate_amendment_02_ambiguity_review import unified_diff
from tracecalib.pilot.conditions import sha256_text

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "artifacts/protocol_amendments/amendment_02_ambiguity_candidates.json"
PRIVATE = (
    ROOT
    / "artifacts/private/protocol_amendments/amendment_02_ambiguity_review_packet.json"
)
REPORT = (
    ROOT
    / "artifacts/private/protocol_amendments/AMENDMENT_02_AMBIGUITY_REVIEW.md"
)
RECEIPT_DIR = ROOT / "artifacts/private/protocol_amendments"
EXPECTED_IDS = {"AMEND02-AMB-01", "AMEND02-AMB-02"}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_candidate(candidate: dict[str, Any]) -> None:
    original = str(candidate["reserve_original_issue_text"])
    transformed = str(candidate["proposed_ambiguity_transformed_issue_text"])
    if sha256_text(original) != candidate["clean_reserve_issue_sha256"]:
        raise ValueError(f"Original issue hash mismatch: {candidate['candidate_id']}")
    if sha256_text(transformed) != candidate["candidate_sha256"]:
        raise ValueError(f"Transformed issue hash mismatch: {candidate['candidate_id']}")
    if unified_diff(original, transformed) != candidate["exact_textual_diff"]:
        raise ValueError(f"Textual diff mismatch: {candidate['candidate_id']}")
    if candidate.get("gold_information_introduced") is not False:
        raise ValueError(f"Gold-information guard failed: {candidate['candidate_id']}")
    if candidate.get("forbidden_fields_loaded") is not False:
        raise ValueError(f"Forbidden-input guard failed: {candidate['candidate_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze explicitly human-approved Amendment 02 ambiguity candidates"
    )
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--reviewed-at-utc")
    args = parser.parse_args()
    reviewed_at = args.reviewed_at_utc or datetime.now(UTC).isoformat()

    public = _load(PUBLIC)
    private = _load(PRIVATE)
    public_by_id = {row["candidate_id"]: row for row in public["candidates"]}
    private_by_id = {row["candidate_id"]: row for row in private["candidates"]}
    if set(public_by_id) != EXPECTED_IDS or set(private_by_id) != EXPECTED_IDS:
        raise ValueError("The approved candidate set does not match the frozen review set")
    if public.get("status") != "HUMAN_SOLVABILITY_REVIEW_PENDING":
        raise ValueError(f"Public candidate packet is not pending: {public.get('status')}")
    if private.get("status") != "HUMAN_SOLVABILITY_REVIEW_PENDING":
        raise ValueError(f"Private candidate packet is not pending: {private.get('status')}")

    notes = {
        "AMEND02-AMB-01": (
            "Although the removed narrative is relatively large, the retained title, "
            "expected stable/latest behavior, complete executable reproducer, "
            "correct-versus-wrong outputs, and environment preserve solvability."
        ),
        "AMEND02-AMB-02": (
            "The retained title, observed mutation behavior, complete reproducer, "
            "output commentary, and environment clearly preserve solvability."
        ),
    }
    receipt_rows = []
    for candidate_id in sorted(EXPECTED_IDS):
        private_row = private_by_id[candidate_id]
        public_row = public_by_id[candidate_id]
        validate_candidate(private_row)
        if public_row["candidate_sha256"] != private_row["candidate_sha256"]:
            raise ValueError(f"Public/private candidate hash mismatch: {candidate_id}")
        validation = {
            "status": "APPROVED",
            "reviewer": args.reviewer,
            "reviewed_at_utc": reviewed_at,
            "solvable": True,
            "notes": notes[candidate_id],
            "decision_source": "explicit_human_SOLVABLE_command",
        }
        public_row["human_validation"] = validation
        private_row["human_validation"] = validation
        receipt_rows.append(
            {
                "candidate_id": candidate_id,
                "original_instance_id": private_row["original_instance_id"],
                "replacement_instance_id": private_row["proposed_reserve_instance_id"],
                "candidate_sha256": private_row["candidate_sha256"],
                "clean_reserve_issue_sha256": private_row[
                    "clean_reserve_issue_sha256"
                ],
                "exact_diff_sha256": sha256_text(private_row["exact_textual_diff"]),
                "perturbation_type": private_row["perturbation_type"],
                "human_validation": validation,
            }
        )

    for payload in (public, private):
        payload["status"] = "HUMAN_VALIDATED_FROZEN"
        payload["frozen_at_utc"] = reviewed_at
        payload["frozen_by"] = args.reviewer
        payload["model_inference_performed"] = False
    _write(PUBLIC, public)
    _write(PRIVATE, private)
    public_digest = _sha256(PUBLIC)
    private_digest = _sha256(PRIVATE)
    PUBLIC.with_suffix(PUBLIC.suffix + ".sha256").write_text(
        f"{public_digest}  {PUBLIC.name}\n", encoding="utf-8"
    )
    PRIVATE.with_suffix(PRIVATE.suffix + ".sha256").write_text(
        f"{private_digest}  {PRIVATE.name}\n", encoding="utf-8"
    )

    report = REPORT.read_text(encoding="utf-8")
    pending = "Status: **PENDING HUMAN REVIEW — NOT FROZEN; NO INFERENCE**"
    if pending not in report:
        raise ValueError("Private review report no longer has the expected pending status")
    report = report.replace(
        pending,
        "Status: **HUMAN-VALIDATED AND FROZEN; NO INFERENCE**",
        1,
    )
    report += (
        "\n## Human solvability decisions\n\n"
        f"Both candidates were explicitly approved as `SOLVABLE` by {args.reviewer} "
        f"at `{reviewed_at}`. Candidate issue text and transformation spans were not "
        "modified during approval.\n"
    )
    REPORT.write_text(report, encoding="utf-8")

    receipt = {
        "schema_version": 1,
        "amendment_id": public["amendment_id"],
        "human_decision": "SOLVABLE",
        "candidate_ids": sorted(EXPECTED_IDS),
        "affected_cell_count": 6,
        "human_reviewer": args.reviewer,
        "human_reviewed_at_utc": reviewed_at,
        "records": receipt_rows,
        "public_packet_sha256_after": public_digest,
        "private_packet_sha256_after": private_digest,
        "model_inference_performed": False,
    }
    receipt_name = f"amendment_02_ambiguity_approval_{reviewed_at.replace(':', '-')}.json"
    _write(RECEIPT_DIR / receipt_name, receipt)
    _write(RECEIPT_DIR / "last_amendment_02_ambiguity_approval_receipt.json", receipt)
    print(
        json.dumps(
            {
                "status": public["status"],
                "candidate_count": len(receipt_rows),
                "affected_cell_count": 6,
                "reviewed_at_utc": reviewed_at,
                "public_sha256": public_digest,
                "private_sha256": private_digest,
                "receipt": str((RECEIPT_DIR / receipt_name).relative_to(ROOT)),
            }
        )
    )


if __name__ == "__main__":
    main()
