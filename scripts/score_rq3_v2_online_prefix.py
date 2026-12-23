"""Score a complete, outcome-blind terminal prefix with the archived policy models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.audit_rq3_v2_frozen_policy_replay import (
    LOCK,
    METHOD,
    RQ1,
    calibrated_probabilities,
    load_verified,
)
from scripts.run_one_time_sealed_test_rq1 import predict_frozen
from scripts.run_rq3_action_admission_gate import digest
from scripts.run_rq3_pro_v2_live_pair import write_json
from tracecalib.features.prefix import CHECKPOINTS, extract_prefix_features, read_trace
from tracecalib.instrumentation.schema import TraceEvent
from tracecalib.instrumentation.uncertainty import validate_uncertainty_coverage


def score(events: list[TraceEvent]) -> dict:
    coverage = validate_uncertainty_coverage(events)
    probe_times = sorted(e.progress for e in events if e.event_type == "uncertainty_probe")
    if (
        coverage["genuine_response_events"] == 0
        or coverage["missing_token_metric_events"]
        or coverage["incomplete_checkpoint_probe_events"]
        or probe_times != sorted(CHECKPOINTS)
    ):
        raise ValueError("The terminal policy input lacks required unmasked measurements")
    features = extract_prefix_features(events, 1.0)
    if features["observed_progress"] != 1.0:
        raise ValueError("The CAL-frozen risk threshold requires a terminal baseline prefix")
    lock = json.loads(LOCK.read_bytes())
    stage_spec = lock["models"][METHOD]
    model_path = Path(stage_spec["path"])
    load_verified(model_path, stage_spec["sha256"])
    stage = joblib.load(model_path)
    rq1_data = RQ1.read_bytes()
    rq1 = json.loads(rq1_data)["models"]["tracecalib_se"]["1.0"]
    required = set(rq1["feature_fields"]) | set(stage["features"])
    if not required.issubset(features):
        raise ValueError(f"Missing required frozen features: {sorted(required - features.keys())}")
    frame = pd.DataFrame([features])
    risk = predict_frozen(frame, rq1)[0]
    stage_probs = stage["model"].predict_proba(frame[stage["features"]].to_numpy(float))
    classes = list(stage["model"].named_steps["classifier"].classes_)
    order = [classes.index(label) for label in stage["classes"]]
    calibrated = calibrated_probabilities(stage_probs[:, order], stage["temperature"])[0]
    winner = int(np.argmax(calibrated))
    return {
        "status": "PASS_OUTCOME_BLIND_TERMINAL_SCORING",
        "run_id": events[0].run_id,
        "model_response_coverage": coverage,
        "risk_score": float(risk),
        "predicted_stage": stage["classes"][winner],
        "stage_confidence": float(calibrated[winner]),
        "final_confidence": features["uncertainty_mean_verbal_confidence"],
        "rq1_frozen_model_sha256": digest(rq1_data),
        "stage_model_sha256": stage_spec["sha256"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trace", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    result = score(read_trace(args.trace))
    write_json(args.out, result | {"trace_sha256": digest(args.trace.read_bytes())})
    print(result["status"])
