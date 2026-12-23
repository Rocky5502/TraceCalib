"""Freeze the authorized RQ3 resource amendment and CAL-only policy parameters."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from scripts.build_rq3_calibration_dataset import FORBIDDEN
from tracecalib.control.rq3_calibration import calibrate_policy_candidates

AUTHORIZATION = (
    "AUTHORIZE RQ3 RESOURCE AMENDMENT: primary matched cost uses tokens, public tests, wall time, "
    "and provider USD; baseline GPU/CPU seconds remain unavailable and are secondary descriptive "
    "measures."
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _cost_vector(features: pd.DataFrame) -> dict[str, Any]:
    if FORBIDDEN.intersection(features.columns):
        raise ValueError("RQ3 resource inputs must be outcome-free")
    if not features["partition"].isin(["train", "calibration"]).all():
        raise ValueError("RQ3 resource inputs must be TRAIN/CAL only")
    if (
        features.empty
        or features["run_id"].isna().any()
        or features["run_id"].duplicated().any()
        or not features["checkpoint"].astype(float).eq(1.0).all()
    ):
        raise ValueError("RQ3 resource inputs require one terminal row per run")
    mapping = {
        "input_tokens": "resource_input_tokens",
        "output_tokens": "resource_output_tokens",
        "tests": "resource_tests_run",
        "wall_seconds": "resource_wall_seconds",
        "provider_cost_usd": "resource_estimated_cost_usd",
    }
    references: dict[str, float] = {}
    weights: dict[str, float] = {}
    measured_zero: list[str] = []
    for dimension, column in mapping.items():
        values = pd.to_numeric(features[column], errors="raise").astype(float)
        if not values.map(math.isfinite).all() or (values < 0).any():
            raise ValueError(f"invalid primary RQ3 resource field: {column}")
        positive = values[values > 0]
        if positive.empty:
            if not (values == 0).all():
                raise ValueError(
                    f"resource dimension is neither positive nor measured zero: {column}"
                )
            references[dimension] = 0.0
            weights[dimension] = 0.0
            measured_zero.append(dimension)
        else:
            reference = float(statistics.median(positive.tolist()))
            references[dimension] = reference
            weights[dimension] = 1.0 / reference
    return {
        "status": "FROZEN",
        "method": "inverse_positive_median_resource_normalization",
        "primary_dimensions": list(mapping),
        "normalization_references": references,
        "weights": weights,
        "measured_zero_dimensions": measured_zero,
        "secondary_descriptive_dimensions": ["local_gpu_seconds", "local_cpu_seconds"],
        "baseline_secondary_values": {
            "local_gpu_seconds": "UNAVAILABLE_NOT_ZERO",
            "local_cpu_seconds": "UNAVAILABLE_NOT_ZERO",
        },
        "component_costs_remain_separately_reportable": True,
    }


def freeze(
    readiness: dict[str, Any],
    candidate: dict[str, Any],
    signals_audit: dict[str, Any],
    features: pd.DataFrame,
    risk: pd.DataFrame,
    stage: pd.DataFrame,
    config: dict[str, Any],
    *,
    authorized_at_utc: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    expected_blockers = {
        "local_gpu_and_cpu_seconds_not_recorded_per_baseline_run",
        "real_adapter_action_smokes_not_executed",
    }
    if readiness.get("population_ready") is not True:
        raise ValueError("RQ3 population gate is not ready")
    if set(readiness.get("blockers") or []) != expected_blockers:
        raise ValueError("unexpected RQ3 readiness blockers")
    if (
        signals_audit.get("status") != "PASS"
        or signals_audit.get("sealed_test_outcomes_opened") is not False
    ):
        raise ValueError("RQ3 CAL signals audit is not clean")
    if len(risk) != 238 or len(stage) != 43:
        raise ValueError("unexpected RQ3 CAL signal census")
    if (
        set(risk["partition"].astype(str)) != {"calibration"}
        or set(stage["partition"].astype(str)) != {"calibration"}
    ):
        raise ValueError("RQ3 threshold inputs must be CAL-only")

    terminal = features[
        features["partition"].astype(str).eq("calibration")
        & features["checkpoint"].astype(float).eq(1.0)
    ][["run_id", "uncertainty_mean_verbal_confidence"]].copy()
    rows = risk.merge(terminal, on="run_id", validate="one_to_one")
    calibration_input = {
        "schema_version": "rq3-calibration-input-v2",
        "sealed_test_outcomes_opened_at_study_level": True,
        "sealed_test_outcomes_used": False,
        "fit_partitions": ["train"],
        "threshold_partition": "calibration",
        "rows": [
            {
                "run_id": row.run_id,
                "partition": "calibration",
                "risk_score": float(row.failure_probability),
                "final_confidence": float(row.uncertainty_mean_verbal_confidence),
                "failure": bool(row.failure),
            }
            for row in rows.itertuples(index=False)
        ],
        "stage_rows": [
            {
                "run_id": row.run_id,
                "partition": "calibration",
                "stage_confidence": float(row.stage_confidence),
                "stage_correct": bool(row.stage_correct),
            }
            for row in stage.itertuples(index=False)
        ],
        "random_seed": int(candidate["candidate_parameters"]["random_matched_budget_seed"]),
    }
    selection = config["candidate_selection"]
    frozen = calibrate_policy_candidates(
        calibration_input,
        risk_grid=selection["risk_threshold_grid"],
        final_confidence_grid=selection["final_confidence_threshold_grid"],
        stage_confidence_grid=selection["stage_confidence_threshold_grid"],
        minimum_stage_precision=float(selection["minimum_stage_precision"]),
        random_seed=int(calibration_input["random_seed"]),
    )
    cost = _cost_vector(features)
    frozen.update(
        {
            "schema_version": "rq3-policy-calibration-resource-amendment-v1",
            "status": "FROZEN_ACTION_SMOKE_PENDING",
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "authorized_at_utc": authorized_at_utc,
            "authorization": AUTHORIZATION,
            "resource_contract": cost,
            "matched_budget_relative_tolerance": float(
                config["cost_contract"]["matched_budget_relative_tolerance"]
            ),
            "real_adapter_action_smoke_status": "PENDING",
            "intervention_launch_allowed": False,
        }
    )
    amendment = {
        "schema_version": "rq3-resource-amendment-v1",
        "status": "AUTHORIZED_AND_FROZEN",
        "authorized_at_utc": authorized_at_utc,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "authorization": AUTHORIZATION,
        "primary_dimensions": cost["primary_dimensions"],
        "secondary_descriptive_dimensions": cost["secondary_descriptive_dimensions"],
        "baseline_gpu_cpu_imputation_performed": False,
        "core_rerun_performed": False,
        "sealed_test_outcomes_used": False,
    }
    amended_readiness = dict(readiness)
    amended_readiness.update(
        {
            "status": "READY_FOR_THRESHOLD_FREEZE",
            "resource_amendment_authorized": True,
            "blockers": [],
            "downstream_gates": ["real_adapter_action_smokes_not_executed"],
        }
    )
    return amendment, amended_readiness, frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--signals-audit", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--risk", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--authorized-at-utc", required=True)
    parser.add_argument("--amendment-out", type=Path, required=True)
    parser.add_argument("--readiness-out", type=Path, required=True)
    parser.add_argument("--frozen-out", type=Path, required=True)
    args = parser.parse_args()
    amendment, readiness, frozen = freeze(
        _load_json(args.readiness),
        _load_json(args.candidate),
        _load_json(args.signals_audit),
        pd.read_parquet(args.features),
        pd.read_parquet(args.risk),
        pd.read_parquet(args.stage),
        yaml.safe_load(args.config.read_text(encoding="utf-8")),
        authorized_at_utc=args.authorized_at_utc,
    )
    for path, payload in (
        (args.amendment_out, amendment),
        (args.readiness_out, readiness),
        (args.frozen_out, frozen),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": frozen["status"], "thresholds_frozen": True}))


if __name__ == "__main__":
    main()
