"""Freeze and execute the last independently reviewed Llama Mini-SWE block."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import continue_rq5_llama_mini as continuation
from scripts import run_rq5_llama_mini_extension as runner
from scripts.run_rq3_action_admission_gate import digest

BATCH = 30
TASK = "sympy__sympy-13852"
VERSION = "SF-COND-07-v3"
APPROVAL = Path("artifacts/audits/rq5_human_condition_approvals_final_20261205.json")
CONDITIONS = Path(
    "artifacts/private/human_review_handoff_20261202/rq5_shared_final_condition_manifest_20261205.json"
)
LOADER = Path("src/tracecalib/pilot/conditions.py")
SCRIPT = Path("scripts/run_rq5_llama_mini_final_block.py")


def validated_manifest() -> dict:
    receipt, manifest = runner.load(APPROVAL), runner.load(CONDITIONS)
    expected = {cell["instance_id"] for cell in runner.load(runner.CANDIDATE)["cells"]}
    [decision] = [row for row in receipt["decisions"] if row["version"] == VERSION]
    [task] = [row for row in manifest["tasks"] if row["instance_id"] == TASK]
    ambiguity = task["ambiguous_specification"]
    if (
        receipt["status"] != "ALL_TEN_HUMAN_APPROVED_SHARED_CONDITIONS_FROZEN"
        or digest(CONDITIONS.read_bytes()) != receipt["final_condition_manifest_sha256"]
        or manifest["status"] != "HUMAN_VALIDATED_FROZEN"
        or manifest["gold_changed_files_used"]
        or len(expected) != 30
        or len(manifest["tasks"]) != len(expected)
        or {row["instance_id"] for row in manifest["tasks"]} != expected
        or decision["instance_id"] != TASK
        or decision["decision"] != "SOLVABLE"
        or ambiguity["human_validation"]["status"] != "APPROVED"
        or ambiguity["human_validation"]["candidate_version"] != VERSION
        or ambiguity["transformed_problem_sha256"] != decision["candidate_sha256"]
    ):
        raise ValueError("Final condition approval does not bind the frozen roster")
    return receipt


def freeze() -> str:
    receipt = validated_manifest()
    path, audit, runs = continuation.paths(BATCH)
    if any(p.exists() for p in (path, audit, runs)):
        raise ValueError("Preserve existing final-block files")
    runner.CONDITIONS = CONDITIONS
    continuation.freeze(BATCH)
    payload = runner.load(path)
    if len(payload["cells"]) != 3 or {row["instance_id"] for row in payload["cells"]} != {TASK}:
        raise ValueError("The final block does not match the unique approved task")
    payload["input_sha256"].update(
        {p.as_posix(): digest(p.read_bytes()) for p in (APPROVAL, CONDITIONS, LOADER, SCRIPT)}
    )
    payload["final_condition_manifest_sha256"] = receipt["final_condition_manifest_sha256"]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return digest(path.read_bytes())


def execute(expected: str) -> dict:
    receipt = validated_manifest()
    runner.FROZEN, runner.AUDIT, runner.RUNS = continuation.paths(BATCH)
    payload = runner.load(runner.FROZEN)
    if payload["final_condition_manifest_sha256"] != receipt["final_condition_manifest_sha256"]:
        raise ValueError("The execution freeze does not bind the final condition manifest")
    runner.CONDITIONS = CONDITIONS
    runner.IMAGES = tuple(payload["image_ids"])
    return runner.execute(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = parser.parse_args()
    if args.freeze:
        print(freeze(), flush=True)
    else:
        report = execute(args.execute)
        print(report["status"], flush=True)
        raise SystemExit(int(report["status"] != "PASS"))
