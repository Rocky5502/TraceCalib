"""Bind RQ3 policies to the authorized checkpoints without reading verifier results."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from scripts.run_rq3_v2_cohort_baseline import (
    APPROVAL,
    COHORT,
    PUBLIC_TEST,
    ROOT,
    digest,
    read,
    write_json,
)
from tracecalib.control.rq3 import Action, DecisionContext, FrozenPolicy, Partition, PolicyName
from tracecalib.control.rq3_pro_v2_policy import decide_v2

CAL = Path("artifacts/frozen/rq3_policy_calibration.966.resource-amended.json")


def observed_public_tests(messages: list[dict]) -> tuple[bool, bool]:
    observed = failed = False
    pending = None
    for message in messages:
        extra = message.get("extra") or {}
        if message["role"] == "assistant":
            actions = extra.get("actions") or []
            pending = actions[0]["command"] if len(actions) == 1 else None
        elif message["role"] in {"user", "tool"} and pending:
            if type(extra.get("returncode")) is int and PUBLIC_TEST.search(pending):
                observed = True
                failed |= extra["returncode"] != 0
            pending = None
    return observed, failed


def policy_grid(cohort: dict, cal: dict, cal_sha256: str) -> list[FrozenPolicy]:
    risk = {"risk_threshold": cal["risk_threshold"]["threshold"]}
    parameters = {
        PolicyName.FINAL_CONFIDENCE_ABSTENTION: {
            "confidence_threshold": cal["final_confidence_threshold"]["threshold"],
        },
        PolicyName.STAGE_BLIND_CONFORMAL: risk,
        PolicyName.MATCHED_MORE_COMPUTE: risk,
        PolicyName.RANDOM_MATCHED_BUDGET: cal["random_matched_budget"],
        PolicyName.TRACECALIB_STAGE_AWARE: risk
        | {
            "stage_confidence_threshold": cal["stage_confidence_threshold"]["threshold"],
        },
    }
    output = []
    for row in cohort["proposed_policies"]:
        name = PolicyName(row["name"])
        if name in parameters:
            output.append(
                FrozenPolicy(name, parameters[name], (Partition.CALIBRATION,), cal_sha256)
            )
        elif name is PolicyName.FIXED_RETRY:
            output.append(FrozenPolicy(name, {"trigger_checkpoint": row["trigger_checkpoint"]}))
        else:
            output.append(FrozenPolicy(name))
    return output


def build(instance: str) -> dict:
    cohort_hash = digest(COHORT.read_bytes())
    cohort, approval, cal = read(COHORT), read(APPROVAL), read(CAL)
    if approval["cohort_sha256"] != cohort_hash or cal["sealed_test_outcomes_used"]:
        raise ValueError("Checkpoint scope or CAL provenance differs from the frozen cohort")
    [task] = [row for row in cohort["tasks"] if row["instance_id"] == instance]
    out = ROOT / instance
    feature_path = out / "terminal_features.json"
    features = read(feature_path)
    if features["status"] != "PASS_OUTCOME_BLIND_TERMINAL_SCORING":
        raise ValueError("A valid outcome-blind terminal prefix is required")
    terminal = out / "terminal_checkpoint.json"
    half = out / "half_checkpoint.json"
    observed_test, failing_test = observed_public_tests(read(terminal)["messages"])
    terminal_context = DecisionContext(
        run_id=features["run_id"],
        partition=Partition.TEST,
        checkpoint=1.0,
        risk_score=features["risk_score"],
        final_confidence=features["final_confidence"],
        predicted_stage=features["predicted_stage"],
        observed_test_failure=failing_test,
    )
    cal_hash = digest(CAL.read_bytes())
    policies = policy_grid(cohort, cal, cal_hash)
    budgets = cohort["proposed_budget_grid"]["additional_completion_tokens"]
    cells = []
    for policy in policies:
        fixed = policy.name is PolicyName.FIXED_RETRY
        state = half if fixed else terminal
        ctx = (
            DecisionContext(run_id=features["run_id"], partition=Partition.TEST, checkpoint=0.5)
            if fixed
            else terminal_context
        )
        decision = decide_v2(policy, ctx, stage_confidence=features["stage_confidence"])
        checkpoint_sha = digest(state.read_bytes()) if state.is_file() else None
        for budget in budgets:
            if checkpoint_sha is None:
                disposition = "MIDPOINT_NOT_REACHED"
            elif decision.action is Action.REEXECUTE and not observed_test:
                disposition = "NO_OBSERVED_PUBLIC_TEST_TO_REPEAT"
            elif budget == 0 and decision.action not in {Action.CONTINUE, Action.ABSTAIN}:
                disposition = "ZERO_ADDED_BUDGET"
            else:
                disposition = "WAITS_FOR_SCOPED_EXECUTION_FREEZE"
            cells.append(
                asdict(decision)
                | {
                    "checkpoint": ctx.checkpoint,
                    "checkpoint_sha256": checkpoint_sha,
                    "budget_completion_tokens": budget,
                    "admission_disposition": disposition,
                    "matched_midpoint_control_required": fixed,
                }
            )
    return {
        "status": "OUTCOME_BLIND_POLICY_DECISIONS",
        "instance_id": instance,
        "repository": task["repo"],
        "cal_sha256": cal_hash,
        "terminal_features_sha256": digest(feature_path.read_bytes()),
        "cells": cells,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("instance_id")
    args = cli.parse_args()
    result = build(args.instance_id)
    write_json(ROOT / args.instance_id / "policy_decisions.json", result)
    print(f"{len(result['cells'])} outcome-blind decisions recorded")
