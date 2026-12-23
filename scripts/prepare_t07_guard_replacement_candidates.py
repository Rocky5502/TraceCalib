"""Prepare outcome-blind, non-executable T07 replacement-screen candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(
    reconciliation: dict[str, Any], reserve: dict[str, Any]
) -> dict[str, Any]:
    reserve_by_source = {
        str(row["source_instance_id"]): row for row in reserve["sources"]
    }
    positions: list[dict[str, Any]] = []
    for case in reconciliation["cases"]:
        if case["classification"] != "D":
            continue
        if case["condition"] != "clean":
            raise ValueError("Only frozen clean-condition candidates are supported")
        candidates = [
            row
            for row in reserve_by_source[case["task"]]["ordered_reserve"]
            if any(
                candidate["instance_id"] == row["instance_id"]
                and candidate["final_eligibility"] == "unscreened_candidate"
                for candidate in case["candidates"]
            )
        ]
        if not candidates:
            raise ValueError(f"No unscreened frozen candidate for {case['run_id']}")
        first = candidates[0]
        if first["repo"] != case["repository"]:
            raise ValueError("Cross-repository replacement is forbidden")
        positions.append(
            {
                "original_run_id": case["run_id"],
                "source_instance_id": case["task"],
                "model_key": case["model"],
                "agent_id": case["agent"],
                "condition": case["condition"],
                "seed": case["seed"],
                "candidate_instance_id": first["instance_id"],
                "candidate_repository": first["repo"],
                "candidate_reserve_position": first["reserve_position"],
                "required_next_step": "OUTCOME_BLIND_AMENDMENT04_TECHNICAL_SCREEN",
                "screen_completed": False,
                "replacement_execution_permitted": False,
            }
        )
    if len(positions) != int(reconciliation["unresolved_guard_stops"]):
        raise ValueError("Candidate count does not match unresolved guard-stop count")
    return {
        "schema_version": 1,
        "status": "CANDIDATE_PENDING_TECHNICAL_SCREEN_NOT_FROZEN",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tranche_id": reconciliation["tranche_id"],
        "outcome_independent": True,
        "inference_performed": False,
        "outcomes_loaded": False,
        "cross_repository_fallback_allowed": False,
        "replacement_execution_permitted": False,
        "selection_rule": "first_unconsumed_candidate_in_frozen_same_repository_order",
        "positions": positions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reconciliation",
        type=Path,
        default=Path("artifacts/protocol_amendments/t07_a04_exclusion_reconciliation.json"),
    )
    parser.add_argument(
        "--reserve",
        type=Path,
        default=Path("artifacts/protocol_amendments/context_feasibility_reserve_order.json"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite candidate manifest: {args.out}")
    payload = build(_load(args.reconciliation), _load(args.reserve))
    payload["input_hashes"] = {
        args.reconciliation.as_posix(): _sha256(args.reconciliation),
        args.reserve.as_posix(): _sha256(args.reserve),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(args.out.suffix + ".sha256").write_text(
        f"{_sha256(args.out)}  {args.out.name}\n", encoding="utf-8"
    )
    print(json.dumps({"status": payload["status"], "positions": len(payload["positions"])}))


if __name__ == "__main__":
    main()
