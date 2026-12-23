"""Open no TEST data while proving that the original RQ3 policy inputs are deployable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.fit_rq2_stage_models import CLASSES, calibrated_probabilities, wide_final_features
from scripts.run_rq3_action_admission_gate import digest, now
from scripts.run_rq3_pro_v2_live_pair import write_json
from tracecalib.instrumentation.schema import Stage

LOCK = Path("artifacts/analysis/rq2_stage_model_v1/rq2_stage_model_lock.json")
CONTRACT = Path("artifacts/protocol_amendments/rq2-stage-model-contract-v1.json")
RQ1 = Path("artifacts/frozen/rq1_models.966.json")
CAL = Path("artifacts/frozen/rq3_policy_calibration.966.resource-amended.json")
METHOD = "full_decomposed_tracecalib"


def load_verified(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Frozen policy input hash mismatch: {path}")
    return data


def audit() -> dict:
    lock = json.loads(LOCK.read_bytes())
    contract = json.loads(load_verified(CONTRACT, lock["contract_sha256"]))
    thresholds = json.loads(CAL.read_bytes())
    model_spec = lock["models"][METHOD]
    model_path = Path(model_spec["path"])
    load_verified(model_path, model_spec["sha256"])
    bundle = joblib.load(model_path)
    if (
        tuple(bundle["classes"]) != tuple(CLASSES)
        or bundle["temperature"] != model_spec["temperature"]
    ):
        raise ValueError("Cached RQ2 stage order or temperature changed")
    source = Path(contract["input"]["stage_feature_source"])
    source_sha = contract["input"]["stage_feature_source_sha256"]
    load_verified(source, source_sha)
    features = pd.read_parquet(source, filters=[("partition", "==", "calibration")])
    if set(features["partition"]) != {"calibration"}:
        raise ValueError("Expected a CAL-only projection")
    targets = lock["artifacts"]["calibration_predictions"]
    cal_path = Path(targets["path"])
    load_verified(cal_path, targets["sha256"])
    held = pd.read_parquet(cal_path).query("method == @METHOD").sort_values("run_id")
    wide = wide_final_features(features).set_index("run_id").loc[held["run_id"]]
    raw = bundle["model"].predict_proba(wide[bundle["features"]].to_numpy(float))
    trained_order = list(bundle["model"].named_steps["classifier"].classes_)
    order = [trained_order.index(label) for label in CLASSES]
    replayed = calibrated_probabilities(raw[:, order], bundle["temperature"])
    expected = held[[f"prob_{stage}" for stage in CLASSES]].to_numpy(float)
    max_delta = float(np.max(np.abs(replayed - expected)))
    if len(held) != 43 or max_delta > 1e-12:
        raise ValueError("Frozen CAL stage replay differs")
    rq1 = json.loads(RQ1.read_bytes())["models"]["tracecalib_se"]["1.0"]
    names = {field for field in rq1["feature_fields"] if field.startswith("uncertainty_mean_")}
    if not names or not names.issubset(bundle["features"]):
        raise ValueError("Frozen policy feature contracts cannot be joined")
    return {
        "status": "PASS_FROZEN_CAL_POLICY_INPUT_REPLAY",
        "completed_at_utc": now(),
        "calibration_rows": len(held),
        "max_stage_probability_absolute_delta": max_delta,
        "online_stage_classes": [Stage(name).value for name in CLASSES],
        "required_uncertainty_fields": sorted(names),
        "risk_cutoff_operating_point": "1.0 terminal",
        "risk_threshold": thresholds["risk_threshold"]["threshold"],
        "stage_confidence_threshold": thresholds["stage_confidence_threshold"]["threshold"],
        "model_sha256": model_spec["sha256"],
        "policy_sha256": digest(CAL.read_bytes()),
        "test_labels_predictions_or_outcomes_read": False,
        "fit_or_calibration_run": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    report = audit()
    write_json(args.out, report)
    print(report["status"])
