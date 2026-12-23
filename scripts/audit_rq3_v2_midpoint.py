"""Verify the actual six-call midpoint and both restored study sandboxes without inference."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

from scripts.preflight_rq3_pro_v2_checkpoint import docker, start_isolated
from scripts.run_rq3_v2_cohort_baseline import (
    COHORT,
    FROZEN,
    MODEL,
    MODEL_KEY,
    ROOT,
    digest,
    now,
    read,
    write_json,
)
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts


def audit(instance: str) -> dict:
    root = ROOT / instance
    freeze = read(FROZEN)
    state_path = root / "half_checkpoint.json"
    state = read(state_path)
    if (
        state["n_calls"] != freeze["midpoint_completed_calls"]
        or state["messages"][-1]["role"] not in {"user", "tool"}
        or state["elapsed_seconds"] >= freeze["native_wall_cap_seconds"]
    ):
        raise ValueError("Captured midpoint did not complete under the frozen clock")
    [task] = [row for row in read(COHORT)["tasks"] if row["instance_id"] == instance]
    context = AdapterContext(
        run_id="rq3-v2-midpoint-audit",
        task_id=instance,
        repository=task["repo"],
        agent_id="mini_swe_agent",
        model_id=MODEL,
        provider="local_transformers",
        seed=freeze["seed"],
    )
    events = MiniSweAgentAdapter(context).normalize_messages(
        recover_format_rejections(state["messages"]),
    )
    verify_native_receipts(
        events, root / "server" / f"{MODEL_KEY}.requests.jsonl", state["n_calls"]
    )
    states = []
    with ExitStack() as stack:
        for _ in range(2):
            cid = start_isolated(stack, state["image_id"])
            image = docker("inspect", "--format", "{{.Image}}", cid)
            cwd = state["cwd"]
            if image != state["image_id"]:
                raise ValueError("Matched midpoint instance does not have the frozen image")
            observed = docker(
                "exec",
                "-w",
                cwd,
                cid,
                "/bin/bash",
                "-c",
                "set -eu; git -c core.fsmonitor=false rev-parse HEAD; "
                "git -c core.fsmonitor=false status --porcelain; "
                "git -c core.fsmonitor=false diff --binary HEAD",
            )
            states.append(digest(observed.encode()))
    if len(set(states)) != 1:
        raise ValueError("The matched midpoint workspace checks differ")
    return {
        "status": "PASS_ACTUAL_MIDPOINT_RESTORE_AND_USAGE",
        "instance_id": instance,
        "checked_at_utc": now(),
        "matched_checkpoint_sha256": digest(state_path.read_bytes()),
        "filesystem_image_id": state["image_id"],
        "common_tracked_state_sha256": states[0],
        "verified_native_request_count": state["n_calls"],
        "remaining_native_calls": freeze["native_step_limit"] - state["n_calls"],
        "remaining_native_wall_seconds": freeze["native_wall_cap_seconds"]
        - state["elapsed_seconds"],
        "independent_restores": 2,
        "additional_model_calls": 0,
        "scored_cells": 0,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("instance_id")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    receipt = audit(args.instance_id)
    write_json(args.out, receipt)
    print(receipt["status"])
