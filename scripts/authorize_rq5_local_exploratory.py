"""Authorize one-time exploratory RQ5 local scoring without a non-inferiority claim."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AUTHORIZATION = (
    "AUTHORIZE RQ5 LOCAL EXPLORATORY DISPOSITION: score the immutable TRAIN/CAL-only LOMO bundle "
    "once on existing TEST features; report effect estimates and intervals without a "
    "non-inferiority threshold or confirmatory portability claim."
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def authorize(candidate: dict[str, Any], *, authorized_at_utc: str) -> dict[str, Any]:
    if candidate.get("status") != "PREPARED_TRAIN_CAL_ONLY":
        raise ValueError("unexpected RQ5 local candidate status")
    if candidate.get("test_outcomes_read") is not False:
        raise ValueError("candidate fitting must remain TEST-outcome-free")
    if candidate.get("target_specific_retuning_allowed") is not False:
        raise ValueError("target-specific retuning must remain disabled")
    frozen = dict(candidate)
    frozen.update(
        {
            "schema_version": "rq5-local-lomo-exploratory-freeze-v1",
            "status": "FROZEN_TRAIN_CAL_ONLY_EXPLORATORY",
            "publication_eligible": True,
            "analysis_role": "exploratory_descriptive_estimation",
            "confirmatory_non_inferiority_claim_allowed": False,
            "non_inferiority_margin": None,
            "authorized_for_one_time_exploratory_scoring": True,
            "authorization": AUTHORIZATION,
            "authorized_at_utc": authorized_at_utc,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "protocol_ready_for_sealed_evaluation": False,
            "sealed_scoring_limit": 1,
            "sealed_scoring_completed": False,
            "note": (
                "The immutable TRAIN/CAL-only coefficients are authorized for one exploratory "
                "TEST scoring pass. No non-inferiority threshold may be selected or claimed."
            ),
        }
    )
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--authorized-at-utc", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-out", type=Path, required=True)
    args = parser.parse_args()
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    frozen = authorize(candidate, authorized_at_utc=args.authorized_at_utc)
    frozen["candidate_sha256"] = _sha256(args.candidate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    args.sha256_out.write_text(_sha256(args.out) + "\n", encoding="utf-8")
    print(json.dumps({"status": frozen["status"], "non_inferiority_margin": None}))


if __name__ == "__main__":
    main()
