"""Apply the authorized empty-candidate rule using preserved verifier evidence."""

from __future__ import annotations

import argparse
import re
from contextlib import ExitStack
from pathlib import Path

from scripts.diagnose_rq3_v2_missing_test_census import BASE, docker, start_isolated
from scripts.run_rq3_v2_cohort_baseline import (
    COHORT,
    FROZEN,
    ROOT,
    VERIFIERS,
    digest,
    exact_inputs,
    now,
    read,
    write_json,
)

AMENDMENT = Path("artifacts/protocol_amendments/rq3-v2-task-owned-collection-failure-v1.json")
DIAGNOSTIC = Path("artifacts/audits/rq3_v2_third_baseline_census_stop.json")
SCRIPT = Path("scripts/reconcile_rq3_v2_collection_failure.py")
RECEIPT = Path("artifacts/audits/rq3_v2_third_baseline_reconciled.json")


def assert_collected_target_error(output: str, *, name: str, package: str, test_file: str) -> None:
    errors = re.findall(r"(?m)^E\s{3}([^\r\n]+)$", output)
    expected = f"ImportError: cannot import name '{name}' from '{package}' ("
    if (
        "collected 0 items / 1 error" not in output
        or f"ERROR {test_file}" not in output
        or len(errors) != 1
        or not errors[0].startswith(expected)
    ):
        raise ValueError("The raw pytest output does not show only the named target import error")


def reconcile(expected: str) -> dict:
    from preflight_rq3_pro_v2_verifier import parse_required

    if digest(AMENDMENT.read_bytes()) != expected:
        raise ValueError("Expected the exact authorized rule")
    rule = read(AMENDMENT)
    case = rule["first_case"]
    instance = case["instance_id"]
    if (
        rule["status"] != "AUTHORIZED_COLLECTION_FAILURE_RECONCILIATION"
        or digest(COHORT.read_bytes()) != rule["cohort_sha256"]
        or digest(DIAGNOSTIC.read_bytes()) != case["existing_diagnostic_sha256"]
    ):
        raise ValueError("The original scope or diagnostic changed")
    _, task, prompt = exact_inputs(instance, digest(FROZEN.read_bytes()))
    if case["source_path"] not in prompt.read_text(encoding="utf-8"):
        raise ValueError("The public issue does not name the exact source path")
    d = read(DIAGNOSTIC)
    root = ROOT / instance
    before = read(root / "acceptance.json")
    native = read(root / "native_receipt.json")
    raw = root / "offline_census_diagnostic"
    original = root / "offline_verification"
    if (
        d["instance_id"] != instance
        or d["parsed_tests"] != 0
        or d["official_reward"] != "0"
        or d["original_attempt_sha256"] != digest((root / "acceptance.json").read_bytes())
        or before["status"] != "UNSCORED_BASELINE_ATTEMPT"
        or (root / "candidate.diff").read_bytes() != b""
        or native["candidate_sha256"] != d["candidate_sha256"]
        or digest((root / "native_trajectory.json").read_bytes()) != native["trajectory_sha256"]
        or digest((root / "terminal_features.json").read_bytes()) != before["features_sha256"]
    ):
        raise ValueError("Original empty candidate, response trace, or verifier record changed")
    for filename, sha in d["artifacts"].items():
        if digest((raw / filename).read_bytes()) != sha:
            raise ValueError(f"Original diagnostic output changed: {filename}")
    if (
        (original / "reward.txt").read_text().strip() != "0"
        or (raw / "reward.txt").read_text().strip() != "0"
        or read(original / "output.json")["tests"]
        or read(raw / "output.json")["tests"]
        or re.findall(r"(?m)^RESULT: (.*)$", (raw / "verifier.log").read_text()) != ["FAILED"]
    ):
        raise ValueError("A reproduced official binary failure with empty census is required")
    config_path = raw / "tests" / "config.json"
    if (
        digest(config_path.read_bytes())
        != read(VERIFIERS)["entries"][instance]["tests/config.json"]["sha256"]
    ):
        raise ValueError("Required test list differs from the frozen verifier cache")
    config = read(config_path)
    required = parse_required(config, "fail_to_pass") | parse_required(config, "pass_to_pass")
    if not required or {name.split("::")[0] for name in required} != {case["test_path"]}:
        raise ValueError("All required tests must be affected by the one collection failure")
    assert_collected_target_error(
        (raw / "run-script-stdout.txt").read_text(),
        name=case["module"],
        package=case["package"],
        test_file=case["test_path"],
    )
    with ExitStack() as stack:
        cid = start_isolated(stack, d["image"])
        cwd, sha = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        if (cwd, sha) != ("/app", task["base_commit"]):
            raise ValueError("Independent pristine container does not match the frozen checkout")
        if docker("exec", "-w", cwd, cid, "git", "ls-files", "--", case["source_path"]):
            raise ValueError("The named new module exists in the pristine checkout")
        python_check = (
            "import importlib, importlib.util, sys, pytest; "
            "owner=importlib.import_module(sys.argv[1]); "
            "assert owner.__file__.startswith('/app/lib/'); "
            "assert importlib.util.find_spec(sys.argv[1]+'.'+sys.argv[2]) is None; "
            "print('HEALTHY_PINNED_IMPORT_PATH')"
        )
        receipt = docker(
            "exec",
            "-w",
            cwd,
            "-e",
            "PYTHONPATH=/app/lib",
            cid,
            "/usr/local/bin/python3.11",
            "-c",
            python_check,
            case["package"],
            case["module"],
        )
    if receipt != "HEALTHY_PINNED_IMPORT_PATH":
        raise ValueError("Independent import-path control did not pass")
    return {
        "status": "SCORED_FROZEN_BASELINE",
        "classification": "VALID_AGENT_UNRESOLVED_TASK_OWNED_COLLECTION_FAILURE",
        "reason": "Empty candidate omits the new module named in the public issue.",
        "instance_id": instance,
        "checked_at_utc": now(),
        "study_cells": 1,
        "resolved": False,
        "reward": 0,
        "required_tests": len(required),
        "parsed_tests": 0,
        "candidate_sha256": d["candidate_sha256"],
        "native": native,
        "features_sha256": before["features_sha256"],
        "freeze_sha256": before["freeze_sha256"],
        "usage_including_probes": before["usage_including_probes"],
        "strict_census_eligible": False,
        "half_checkpoint_sha256": digest((root / "half_checkpoint.json").read_bytes()),
        "terminal_checkpoint_sha256": digest((root / "terminal_checkpoint.json").read_bytes()),
        "before_sha256": d["original_attempt_sha256"],
        "amendment_sha256": expected,
        "diagnostic_sha256": digest(DIAGNOSTIC.read_bytes()),
        "script_sha256": digest(SCRIPT.read_bytes()),
        "model_calls_added": 0,
        "pinned_base_commit": task["base_commit"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--expected", required=True)
    args = cli.parse_args()
    if RECEIPT.exists():
        raise SystemExit("Keep the immutable reconciliation receipt")
    result = reconcile(args.expected)
    write_json(RECEIPT, result)
    print(result["classification"])
