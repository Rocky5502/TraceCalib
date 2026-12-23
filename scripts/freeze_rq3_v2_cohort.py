"""Freeze the outcome-blind V2 sample independently of intervention execution."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.run_rq3_action_admission_gate import digest, now
from scripts.run_rq3_pro_v2_live_pair import write_json

SCREEN = Path("artifacts/audits/rq3_v2_platform_image_manifest_screen.json")
LIVE = Path("artifacts/audits/rq3_pro_v2_structured_live_pair_v1.json")
REPLAY = Path("artifacts/audits/rq3_v2_frozen_policy_replay.json")
CANDIDATE = Path("artifacts/protocol_amendments/rq3-mini-swe-paired-recovery-v2.candidate.json")
SCOPE = Path("artifacts/protocol_amendments/rq3-swebench-pro-v2-scope-approved.json")


def freeze() -> dict:
    image_screen, gate, replay, design, scope = [
        json.loads(path.read_bytes()) for path in (SCREEN, LIVE, REPLAY, CANDIDATE, SCOPE)
    ]
    if (
        gate["status"] != "PASS_EXCLUDED_LIVE_PAIR"
        or replay["status"] != "PASS_FROZEN_CAL_POLICY_INPUT_REPLAY"
        or image_screen["outcomes_read"]
    ):
        raise ValueError("Cohort selection requires the accepted feasibility and policy checks")
    rows = image_screen["rows"]
    counts = Counter(row["repo"] for row in rows)
    if len(counts) != 3 or set(counts.values()) != {12} or len(rows) != 36:
        raise ValueError("The ranked outcome-blind pool requires 12 tasks in each of three repos")
    excluded = scope["feasibility_fixture"]["instance_id"]
    if len({r["instance_id"] for r in rows}) != len(rows) or any(
        row["instance_id"] == excluded or row["status"] != "DIGEST_VERIFIED" for row in rows
    ):
        raise ValueError("Cohort includes an excluded, duplicate or unpinned task")
    contrasts = design["statistics_candidate"]["co_primary_post_confirmatory_contrasts"]
    inputs = (SCREEN, LIVE, REPLAY, CANDIDATE, SCOPE)
    return {
        "schema_version": 1,
        "status": "COHORT_FROZEN_EXECUTION_PENDING",
        "frozen_at_utc": now(),
        "scientific_role": design["scientific_role"],
        "original_h3_disposition": "UNTESTED",
        "dataset_revision": scope["dataset_revision"],
        "verifier_revision": scope["harness_revision"],
        "model": design["intended_scope"]["model"],
        "model_revision": design["intended_scope"]["model_revision"],
        "agent": design["intended_scope"]["agent"],
        "selection_seed": image_screen["selection_seed"],
        "selection_rule": "First 12 ascending SHA256-ranked Python tasks in each repository",
        "excluded_fixtures": [excluded],
        "repository_counts": dict(counts),
        "tasks": rows,
        "proposed_budget_grid": design["budget_grid_candidate"],
        "proposed_policies": design["policy_registry_candidate"],
        "required_risk_checkpoint": replay["risk_cutoff_operating_point"],
        "proposed_policy_budget_slots": len(rows) * len(design["policy_registry_candidate"])
        * len(design["budget_grid_candidate"]["additional_completion_tokens"]),
        "storage_basis": {
            "max_compressed_image_bytes": max(row["compressed_layer_bytes"] for row in rows),
            "non_deduplicated_compressed_bytes_all_tasks": sum(
                row["compressed_layer_bytes"] for row in rows
            ),
            "operational_rule": "Use one task working set at a time and check disk before pulling.",
        },
        "analysis": {
            "primary_comparisons": contrasts,
            "reporting": (
                "Repository-specific effects, task-weighted aggregate and "
                "equal-repository sensitivity."
            ),
            "intervals": (
                "Task bootstrap stratified within the three observed repositories, conditional on "
                "them."
            ),
            "sign_flips": (
                "Enumerate all eight repository assignments and adjust the frozen comparison "
                "family."
            ),
            "technical_failures": (
                "Preserve and report every attempt with complete-pair denominators."
            ),
        },
        "execution_allowed": False,
        "remaining_execution_dependencies": [
            "Bind pinned V2 task prompt and online Mini-SWE checkpoints to the actual study "
            "runner.",
            "Exercise baseline uncertainty probes without action-decoder masking, then verify "
            "the required risk and stage fields.",
            "Freeze resource reservations, branch rules, cache working set and terminal scoring "
            "on the actual runner.",
        ],
        "input_sha256": {
            path.as_posix(): digest(path.read_bytes()) for path in inputs
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = freeze()
    write_json(args.out, result)
    print(result["status"])
