"""Freeze the RQ3 cost vector only from complete eligible resource accounting."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(readiness: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    if readiness.get("population_ready") is not True or readiness.get("status") != "READY":
        raise ValueError("RQ3 population gate is not ready")
    vector = candidate["candidate_parameters"]["cost_vector"]
    missing_required = {"local_gpu_seconds", "local_cpu_seconds"}.intersection(
        vector.get("unavailable_dimensions") or []
    )
    if missing_required:
        raise ValueError(f"required resource dimensions unavailable: {sorted(missing_required)}")
    if not any(float(value) > 0 for value in vector["weights"].values()):
        raise ValueError("cost vector has no positive weights")
    return {
        **vector,
        "status": "FROZEN",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "matched_budget_relative_tolerance": candidate["candidate_parameters"][
            "matched_budget_relative_tolerance"
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = freeze(_load(args.readiness), _load(args.candidate))
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"]}))


if __name__ == "__main__":
    main()
