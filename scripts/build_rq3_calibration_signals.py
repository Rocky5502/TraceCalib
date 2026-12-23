"""Build leakage-safe RQ3 CAL risk and stage-correctness signals from frozen models."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

try:
    from scripts.run_one_time_sealed_test_rq1 import predict_frozen
except ModuleNotFoundError:  # Direct `python scripts/...py` execution.
    from run_one_time_sealed_test_rq1 import predict_frozen


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    rq1_bundle: dict,
    stage_predictions: pd.DataFrame,
    stage_targets: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if rq1_bundle.get("status") != "FROZEN_TRAIN_FIT_CALIBRATION_CALIBRATED":
        raise ValueError("RQ1 model bundle is not frozen")
    if set(outcomes["partition"].astype(str)) - {"train", "calibration"}:
        raise ValueError("sealed TEST outcomes entered the RQ3 calibration builder")
    terminal = features[
        features["partition"].eq("calibration") & features["checkpoint"].eq(1.0)
    ].copy()
    if terminal["run_id"].duplicated().any() or terminal["run_id"].nunique() != 238:
        raise ValueError("expected exactly 238 unique CAL terminal feature rows")
    cal_outcomes = outcomes[outcomes["partition"].eq("calibration")].copy()
    if cal_outcomes["run_id"].duplicated().any() or cal_outcomes["run_id"].nunique() != 238:
        raise ValueError("expected exactly 238 unique CAL outcomes")
    params = rq1_bundle["models"]["tracecalib_se"]["1.0"]
    terminal["failure_probability"] = predict_frozen(terminal, params)
    risk = terminal.merge(
        cal_outcomes[["run_id", "resolved"]], on="run_id", validate="one_to_one"
    )
    risk["failure"] = (~risk["resolved"].astype(bool)).astype(int)
    risk["method"] = "tracecalib_se"
    risk = risk[
        [
            "run_id", "task_id", "repository", "condition", "agent_id", "model_id",
            "partition", "checkpoint", "method", "failure_probability", "failure", "resolved",
        ]
    ].sort_values("run_id").reset_index(drop=True)

    stage = stage_predictions[
        stage_predictions["method"].eq("full_decomposed_tracecalib")
    ].copy()
    if stage["run_id"].duplicated().any() or stage["run_id"].nunique() != 43:
        raise ValueError("expected 43 frozen full-model CAL stage predictions")
    targets = stage_targets[stage_targets["partition"].eq("calibration")][
        ["run_id", "packet_id", "final_stage", "resolution_source"]
    ].copy()
    joined = stage.merge(targets, on="run_id", validate="one_to_one")
    if len(joined) != 43:
        raise ValueError("not every frozen CAL stage prediction has a locked human target")
    probability_fields = sorted(column for column in joined if column.startswith("prob_"))
    joined["stage_confidence"] = joined[probability_fields].max(axis=1)
    joined["stage_correct"] = joined["predicted_stage"].eq(joined["final_stage"])
    stage_result = joined[
        [
            "packet_id", "run_id", "task_id", "repository", "condition", "agent_id",
            "model_id", "partition", "method", *probability_fields, "predicted_stage",
            "stage_confidence", "final_stage", "stage_correct", "resolution_source",
        ]
    ].sort_values("run_id").reset_index(drop=True)
    return risk, stage_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--rq1-models", type=Path, required=True)
    parser.add_argument("--rq2-lock", type=Path, required=True)
    parser.add_argument("--stage-predictions", type=Path, required=True)
    parser.add_argument("--stage-targets", type=Path, required=True)
    parser.add_argument("--risk-out", type=Path, required=True)
    parser.add_argument("--stage-out", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    args = parser.parse_args()

    rq2_lock = json.loads(args.rq2_lock.read_text(encoding="utf-8"))
    if rq2_lock.get("status") != "MODEL_AND_ALL_TEST_FEATURE_PREDICTIONS_LOCKED_TEST_LABELS_UNSEEN":
        raise ValueError("RQ2 stage model lock is not valid")
    if _sha256(args.stage_predictions) != rq2_lock["artifacts"]["calibration_predictions"]["sha256"]:
        raise ValueError("RQ2 CAL prediction hash differs from the frozen lock")

    risk, stage = build(
        pd.read_parquet(args.features),
        pd.read_parquet(args.outcomes),
        json.loads(args.rq1_models.read_text(encoding="utf-8")),
        pd.read_parquet(args.stage_predictions),
        pd.read_parquet(args.stage_targets),
    )
    for output in (args.risk_out, args.stage_out, args.audit_out):
        output.parent.mkdir(parents=True, exist_ok=True)
    risk.to_parquet(args.risk_out, index=False)
    stage.to_parquet(args.stage_out, index=False)
    audit = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS",
        "scope": "RQ3_CAL_ONLY_FROZEN_MODEL_SIGNALS",
        "sealed_test_outcomes_opened": False,
        "fit_or_calibration_performed": False,
        "retuning_performed": False,
        "risk_rows": len(risk),
        "stage_rows": len(stage),
        "stage_correct_rows": int(stage["stage_correct"].sum()),
        "inputs": {
            str(path): _sha256(path)
            for path in (
                args.features, args.outcomes, args.rq1_models, args.rq2_lock,
                args.stage_predictions, args.stage_targets,
            )
        },
        "outputs": {
            str(args.risk_out): _sha256(args.risk_out),
            str(args.stage_out): _sha256(args.stage_out),
        },
    }
    args.audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "risk_rows": len(risk), "stage_rows": len(stage)}))


if __name__ == "__main__":
    main()
