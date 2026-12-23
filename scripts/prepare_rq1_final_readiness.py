from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tracecalib.analysis.contracts import CHECKPOINTS, OUTCOME_FIELDS
from tracecalib.analysis.rq1_models import METHOD_FEATURES, RQ1Method, fit_rq1_risk_model

DIRECT_BASELINES = {
    "verbal_confidence": ("uncertainty_mean_verbal_confidence",),
    "token_likelihood_entropy": (
        "uncertainty_mean_mean_token_logprob",
        "uncertainty_mean_mean_token_entropy",
    ),
    "self_consistency": ("uncertainty_mean_self_consistency",),
    "sample_disagreement": ("uncertainty_mean_sample_disagreement",),
    "trajectory_statistics": (
        "event_count",
        "unique_stage_count",
        "stage_transition_rate",
        "input_tokens",
        "output_tokens",
        "tool_error_fraction",
        "action_repeat_rate",
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_readiness(features: pd.DataFrame, outcomes: pd.DataFrame) -> dict[str, Any]:
    if leaked := OUTCOME_FIELDS.intersection(features.columns):
        raise ValueError(f"outcomes leaked into RQ1 feature table: {sorted(leaked)}")
    if "test" in set(outcomes["partition"].astype(str)):
        raise ValueError("sealed TEST outcome supplied to RQ1 readiness")
    unsealed_features = features[features["partition"].isin({"train", "calibration"})].copy()
    methods: dict[str, dict[str, Any]] = {}
    for method, fields in DIRECT_BASELINES.items():
        missing_fields = sorted(set(fields).difference(features.columns))
        missing_values = (
            int(features[list(fields)].isna().sum().sum()) if not missing_fields else len(features)
        )
        ready = not missing_fields and missing_values == 0
        methods[method] = {
            "status": "READY" if ready else "BLOCKED",
            "required_fields": list(fields),
            "missing_fields": missing_fields,
            "missing_values": missing_values,
            "reason": (
                f"all {features['run_id'].nunique()} accepted runs provide the required "
                "outcome-blind checkpoint fields"
                if ready
                else "required outcome-blind fields are incomplete"
            ),
        }

    fitted_methods: tuple[RQ1Method, ...] = ("scalar_temporal_model", "tracecalib_se")
    for method in fitted_methods:
        checkpoints: list[dict[str, Any]] = []
        error: str | None = None
        for checkpoint in CHECKPOINTS:
            try:
                model = fit_rq1_risk_model(
                    unsealed_features,
                    outcomes,
                    method=method,
                    checkpoint=checkpoint,
                )
                calibration = unsealed_features[
                    (unsealed_features["partition"] == "calibration")
                    & (unsealed_features["checkpoint"].astype(float) == checkpoint)
                ]
                scores = model.predict_failure_probability(calibration)
                checkpoints.append(
                    {
                        "checkpoint": checkpoint,
                        "train_rows": int(
                            (
                                (unsealed_features["partition"] == "train")
                                & (unsealed_features["checkpoint"].astype(float) == checkpoint)
                            ).sum()
                        ),
                        "calibration_rows": len(calibration),
                        "finite_calibrated_scores": bool(pd.Series(scores).notna().all()),
                        "model_persisted": False,
                    }
                )
            except ValueError as exc:
                error = str(exc)
                break
        ready = error is None and len(checkpoints) == len(CHECKPOINTS)
        methods[method] = {
            "status": "READY" if ready else "BLOCKED",
            "required_fields": list(METHOD_FEATURES[method]),
            "checkpoint_smokes": checkpoints,
            "reason": (
                "TRAIN fitting and CALIBRATION calibration passed at all four checkpoints"
                if ready
                else f"leakage-safe fit/calibration smoke failed: {error}"
            ),
        }

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": (
            "READY"
            if all(row["status"] == "READY" for row in methods.values())
            else "BLOCKED"
        ),
        "scope": "RQ1_IMPLEMENTATION_AND_INPUT_READINESS_ONLY",
        "accepted_feature_runs": int(features["run_id"].nunique()),
        "accepted_checkpoint_rows": len(features),
        "train_outcome_runs": int((outcomes["partition"] == "train").sum()),
        "calibration_outcome_runs": int((outcomes["partition"] == "calibration").sum()),
        "sealed_test_outcomes_loaded": False,
        "methods": methods,
        "final_inference_run": False,
        "result_claims_generated": False,
        "publication_eligible": False,
    }


def _report(payload: dict[str, Any], artifact_path: Path) -> str:
    lines = [
        "# RQ1 final readiness",
        "",
        f"Status: **{payload['status']}**",
        "",
        "This is implementation and input readiness only. Sealed TEST outcomes were not opened, "
        "no TEST inference was run, and no empirical RQ1 claim was generated.",
        "",
        "## Evidence",
        "",
        f"- Accepted feature runs: **{payload['accepted_feature_runs']}**",
        f"- Checkpoint rows: **{payload['accepted_checkpoint_rows']}**",
        f"- TRAIN outcomes available: **{payload['train_outcome_runs']}**",
        f"- CALIBRATION outcomes available: **{payload['calibration_outcome_runs']}**",
        "- SEALED TEST outcomes loaded: **NO**",
        "",
        "## Method readiness",
        "",
        "| Method | Status | Exact evidence |",
        "|---|---|---|",
    ]
    for name, row in payload["methods"].items():
        lines.append(f"| {name} | {row['status']} | {row['reason']} |")
    lines.extend(
        [
            "",
            f"Machine-readable audit: `{artifact_path.as_posix()}`.",
            "",
            "The fitted objects used for readiness smokes were not persisted. Final fitting, "
            "threshold selection, sealed evaluation, intervals, and claims remain pending.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit leakage-safe RQ1 implementation readiness")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    args = parser.parse_args()
    payload = build_readiness(pd.read_parquet(args.features), pd.read_parquet(args.outcomes))
    payload["inputs"] = {
        "features": {"path": str(args.features), "sha256": _sha256(args.features)},
        "outcomes": {"path": str(args.outcomes), "sha256": _sha256(args.outcomes)},
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.report_out.write_text(_report(payload, args.audit_out), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "methods": len(payload["methods"])}))


if __name__ == "__main__":
    main()
