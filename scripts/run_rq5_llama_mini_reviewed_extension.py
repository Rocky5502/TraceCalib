"""Execute bounded Mini-SWE blocks using the exact approved condition subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import continue_rq5_llama_mini as continuation
from scripts import run_rq5_llama_mini_extension as runner
from scripts.run_rq3_action_admission_gate import digest

APPROVAL = Path("artifacts/audits/rq5_human_condition_approvals_20261205.json")
CONDITIONS = Path(
    "artifacts/private/human_review_handoff_20261202/rq5_approved_condition_subset_20261205.json"
)
LOADER = Path("src/tracecalib/pilot/conditions.py")
SCRIPT = Path("scripts/run_rq5_llama_mini_reviewed_extension.py")


def check_reviewed_subset() -> None:
    receipt, manifest = runner.load(APPROVAL), runner.load(CONDITIONS)
    approved = {
        row["instance_id"]: (row["candidate_sha256"], row["version"])
        for row in receipt["decisions"]
        if row["decision"] == "SOLVABLE"
    }
    reviewed = {
        row["instance_id"]: (
            row["ambiguous_specification"]["transformed_problem_sha256"],
            row["ambiguous_specification"]["human_validation"]["candidate_version"],
        )
        for row in manifest["tasks"]
    }
    if (
        digest(CONDITIONS.read_bytes()) != receipt["approved_subset_sha256"]
        or manifest["status"] != "HUMAN_VALIDATED_FROZEN"
        or manifest["gold_changed_files_used"]
        or len(manifest["tasks"]) != len(approved)
        or approved != reviewed
        or len(approved) != 9
        or any(
            row["ambiguous_specification"]["human_validation"]["status"] != "APPROVED"
            for row in manifest["tasks"]
        )
    ):
        raise ValueError("The frozen approvals and executable condition subset differ")


def freeze(batch: int) -> str:
    check_reviewed_subset()
    path, audit, runs = continuation.paths(batch)
    if any(p.exists() for p in (path, audit, runs)):
        raise ValueError("Preserve existing tranche files")
    runner.CONDITIONS = CONDITIONS
    continuation.freeze(batch)
    payload = runner.load(path)
    payload["input_sha256"].update(
        {p.as_posix(): digest(p.read_bytes()) for p in (APPROVAL, CONDITIONS, LOADER, SCRIPT)}
    )
    payload["reviewed_subset_sha256"] = digest(CONDITIONS.read_bytes())
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return digest(path.read_bytes())


def execute(batch: int, expected: str) -> dict:
    check_reviewed_subset()
    runner.FROZEN, runner.AUDIT, runner.RUNS = continuation.paths(batch)
    payload = runner.load(runner.FROZEN)
    if payload["reviewed_subset_sha256"] != digest(CONDITIONS.read_bytes()):
        raise ValueError("Execution manifest does not bind the approved subset")
    runner.CONDITIONS = CONDITIONS
    runner.IMAGES = tuple(payload["image_ids"])
    return runner.execute(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True, choices=range(21, 30))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = parser.parse_args()
    if args.freeze:
        print(freeze(args.batch), flush=True)
    else:
        report = execute(args.batch, args.execute)
        print(report["status"], flush=True)
        raise SystemExit(int(report["status"] != "PASS"))
