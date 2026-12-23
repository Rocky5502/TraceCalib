"""Freeze RQ3 thresholds only after the prespecified population gate passes."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.control.rq3_calibration import calibrate_policy_candidates


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(
    readiness: dict[str, Any], predictions: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    if readiness.get("population_ready") is not True or readiness.get("status") != "READY":
        raise ValueError("RQ3 population gate is not ready")
    selection = config["candidate_selection"]
    result = calibrate_policy_candidates(
        predictions,
        risk_grid=selection["risk_threshold_grid"],
        final_confidence_grid=selection["final_confidence_threshold_grid"],
        stage_confidence_grid=selection["stage_confidence_threshold_grid"],
        minimum_stage_precision=float(selection["minimum_stage_precision"]),
        random_seed=int(predictions["random_seed"]),
    )
    result["status"] = "FROZEN"
    result["frozen_at_utc"] = datetime.now(UTC).isoformat()
    return result


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    payload = freeze(_load(args.readiness), _load(args.predictions), config)
    payload["prediction_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"]}))


if __name__ == "__main__":
    main()
