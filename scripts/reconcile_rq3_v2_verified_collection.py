"""Apply the exact authorized RQ3 collection dispositions without new inference."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scripts import run_rq3_v2_cohort_baseline as base
from scripts.finish_rq3_v2_midpoint import load as load_midpoint
from scripts.reconcile_rq3_v2_partial_census import RECONCILED, sha, statuses
from tracecalib.instrumentation.uncertainty import request_log_usage

STEM = "rq3-v2-verified-collection-recovery-v1"
EXPECTED = "447f12675603cd71035ed4ea4f80c759b34772258281fb4228c3490d088c23b0"
AMENDMENTS = Path("artifacts/protocol_amendments")
CANDIDATE = AMENDMENTS / f"{STEM}.candidate.json"
APPROVAL = AMENDMENTS / f"{STEM}.approved.json"
AUDITS = Path("artifacts/audits")
BASELINE = AUDITS / "rq3_v2_roster15_collection_reconciled.json"
MIDPOINT = AUDITS / "rq3_v2_roster14_midpoint_collection_reconciled.json"


def verify_hashes(root: Path, files: dict[str, str]) -> None:
    if any(sha(root / name) != expected for name, expected in files.items()):
        raise ValueError("A frozen or diagnostic artifact changed")


def exact_case(position: int, audit_name: str) -> tuple[Path, dict, set[str]]:
    from scripts.preflight_rq3_pro_v2_verifier import parse_required

    rule, approval = base.read(CANDIDATE), base.read(APPROVAL)
    if (
        sha(CANDIDATE) != EXPECTED
        or approval["status"] != "AUTHORIZED_OFFLINE_RECONCILIATION"
        or approval["candidate_sha256"] != EXPECTED
        or sha(base.COHORT) != rule["cohort_sha256"]
        or sha(base.FROZEN) != rule["baseline_freeze_sha256"]
        or rule["eligible_reward"] != 0
        or rule["strict_census_eligible"]
    ):
        raise ValueError("The exact author-approved offline rule is required")
    [case] = [row for row in rule["prespecified_cases"] if row["roster_position"] == position]
    path = AUDITS / audit_name
    if sha(path) != case["audit_sha256"]:
        raise ValueError("The frozen diagnosis changed")
    evidence = base.read(path)
    instance = base.read(base.FROZEN)["task_order"][position - 1]
    base.exact_inputs(instance, rule["baseline_freeze_sha256"])
    root = base.ROOT / instance
    original = root / "offline_verification" if position == 15 else root / "mid_finish/1024/grade"
    entries = base.read(base.VERIFIERS)["entries"][instance]
    verify_hashes(original, {name: row["sha256"] for name, row in entries.items()})
    if (
        sha(original / "candidate.diff") != case["candidate_sha256"]
        or case["candidate_sha256"] != evidence["candidate_sha256"]
        or (original / "reward.txt").read_text().strip() != "0"
        or statuses(original / "output.json")
    ):
        raise ValueError("The original verifier stop did not reproduce the recorded census")
    config = base.read(original / "tests/config.json")
    required = parse_required(config, "fail_to_pass") | parse_required(config, "pass_to_pass")
    if len(required) != evidence["required_tests"]:
        raise ValueError("The required-test census changed")
    return root, evidence, required


def zero_case(path: Path, hashes: dict[str, str], files: set[str]) -> str:
    verify_hashes(path, hashes)
    stdout = (path / "run-script-stdout.txt").read_text(encoding="utf-8")
    if (
        statuses(path / "output.json")
        or (path / "reward.txt").read_text().strip() != "0"
        or (path / "run-script-stderr.txt").read_text().strip()
        or set(re.findall(r"(?m)^ERROR (\S+)", stdout)) != files
        or re.findall(r"(?m)^RESULT: (.*)$", (path / "verifier.log").read_text()) != ["FAILED"]
    ):
        raise ValueError("The replay has an unexplained error or different reward")
    return stdout


def identity(audit: str, candidate: str, original: str) -> dict:
    return {
        "amendment_sha256": EXPECTED,
        "approval_sha256": sha(APPROVAL),
        "diagnostic_audit_sha256": sha(AUDITS / audit),
        "original_attempt_sha256": original,
        "candidate_sha256": candidate,
        "classification": "VALID_AGENT_UNRESOLVED",
        "reward": 0,
        "resolved": False,
        "strict_census_eligible": False,
        "missing_statuses_imputed": False,
        "model_calls_added": 0,
        "checked_at_utc": base.now(),
    }


def baseline() -> tuple[Path, dict]:
    diag = "rq3_v2_roster15_dual_census_stop.json"
    root, evidence, required = exact_case(15, diag)
    attempt = root / "acceptance.json"
    record = base.read(attempt)
    native = base.read(root / "native_receipt.json")
    replay = root / "offline_census_comparison"
    comparison = base.read(replay / "comparison.json")
    outcomes = {row["mode"]: row for row in comparison["results"]}
    test = evidence["required_test_file"]
    candidate = zero_case(replay / "candidate", outcomes["candidate"]["hashes"], {test})
    pristine = zero_case(replay / "pristine", outcomes["pristine"]["hashes"], {test})
    patch = (root / "candidate.diff").read_text(encoding="utf-8")
    source = evidence["source"]
    if (
        record["status"] != "UNSCORED_BASELINE_ATTEMPT"
        or sha(attempt) != evidence["original_attempt_sha256"]
        or sha(replay / "comparison.json") != evidence["offline_comparison_sha256"]
        or comparison["model_calls"]
        or record["instance_id"] != evidence["instance_id"]
        or native["candidate_sha256"] != evidence["candidate_sha256"]
        or sha(root / "candidate.diff") != native["candidate_sha256"]
        or sha(root / "native_trajectory.json") != native["trajectory_sha256"]
        or sha(root / "terminal_features.json") != record["features_sha256"]
        or sha(root / "server" / f"{base.MODEL_KEY}.requests.jsonl") != record["request_log_sha256"]
        or {name.split("::")[0] for name in required} != {test}
        or re.findall(r"(?m)^E {3}(\S.*)$", candidate) != ["SyntaxError: invalid syntax"]
        or f'File "/app/{source}", line ' not in candidate
        or not any(
            line[8:].strip()
            in {part[1:].strip() for part in patch.splitlines() if part.startswith("+")}
            for line in candidate.splitlines()
            if line.startswith("E       ") and line.strip().startswith("E")
        )
        or re.findall(r"(?m)^E {3}(\S.*)$", pristine)
        != [
            f"ImportError: cannot import name '{evidence['new_symbol']}' "
            f"from '{source.removesuffix('.py').replace('/', '.')}' (/app/{source})"
        ]
    ):
        raise ValueError("Position 15 does not meet all authorized conditions")
    record.pop("error")
    return root, record | identity(diag, native["candidate_sha256"], sha(attempt)) | {
        "status": "SCORED_FROZEN_BASELINE",
        "study_cells": 1,
        "native": native,
        "required_tests": len(required),
        "parsed_tests": 0,
        "required_tests_passed": 0,
        "missing_required_tests": len(required),
        "half_checkpoint_sha256": sha(root / "half_checkpoint.json"),
        "terminal_checkpoint_sha256": sha(root / "terminal_checkpoint.json"),
    }


def midpoint() -> tuple[Path, dict, dict]:
    diag = "rq3_v2_roster14_midpoint_1024_collection_stop.json"
    root, evidence, required = exact_case(14, diag)
    out = root / "mid_finish"
    branch = out / "1024"
    attempt = out / "acceptance.json"
    record = base.read(attempt)
    _, freeze = load_midpoint(root.name, record["manifest_sha256"])
    [action] = [row for row in freeze["branches"] if row["budget_completion_tokens"] == 1024]
    comparison_path = out / "offline_census_comparison/comparison.json"
    comparison = base.read(comparison_path)
    prior = base.read(RECONCILED)
    pristine = root / "offline_census_diagnostic"
    pristine_file, missing_file = (
        "openlibrary/tests/solr/test_update_work.py",
        "openlibrary/tests/solr/test_utils.py",
    )
    verify_hashes(pristine, base.read(root / "offline_census_diagnostic.json")["artifacts"])
    observed = statuses(pristine / "output.json")
    stdout = zero_case(
        comparison_path.parent / "candidate",
        comparison["candidate_artifacts_sha256"],
        {pristine_file, missing_file},
    )
    native = base.read(branch / "native_suffix.json")
    usage = request_log_usage(branch / "suffix_requests.jsonl")
    deleted = evidence["existing_required_module_deleted"]
    patch = (branch / "candidate.diff").read_text(encoding="utf-8")
    if (
        record["status"] != "UNSCORED_FIXED_RETRY_CONTINUATION"
        or sha(attempt) != evidence["original_panel_sha256"]
        or sha(comparison_path) != evidence["comparison_sha256"]
        or comparison["model_calls"]
        or comparison["instance_id"] != root.name
        or sha(RECONCILED) != evidence["existing_pristine_reconciliation_sha256"]
        or prior["instance_id"] != root.name
        or prior["parsed_tests"] != evidence["pristine_observed_required"]
        or sha(root / "offline_census_diagnostic.json")
        != comparison["identical_pristine_control_sha256"]
        or sha(root / "mid_control/acceptance.json") != evidence["control_sha256"]
        or sha(root / "mid_control/offline_grade.json") != evidence["control_grade_sha256"]
        or sha(branch / "native_suffix.json") != evidence["candidate_native_receipt_sha256"]
        or sha(branch / "suffix_requests.jsonl") != evidence["candidate_request_log_sha256"]
        or usage != evidence["candidate_native_usage"]
        or usage["requests"] != native["completed_native_calls"]
        or native["candidate_sha256"] != evidence["candidate_sha256"]
        or sha(branch / "candidate.diff") != native["candidate_sha256"]
        or f"diff --git a/{deleted} b/{deleted}\ndeleted file mode " not in patch
        or len(required & observed.keys()) != evidence["pristine_observed_required"]
        or {name.split("::")[0] for name in required - observed.keys()} != {missing_file}
        or {name.split("::")[0] for name in required & observed.keys()} != {pristine_file}
        or re.findall(r"(?m)^E {3}(\S.*)$", stdout)
        != [
            "ImportError: cannot import name 'update_work' from 'openlibrary.solr' "
            "(/app/openlibrary/solr/__init__.py)",
            "ModuleNotFoundError: No module named 'openlibrary.solr.utils'",
        ]
        or [row["budget_completion_tokens"] for row in record["rows"]] != [0, 512]
        or not action["admitted_shell_action"]
    ):
        raise ValueError("Position 14 does not meet all authorized conditions")
    grade = identity(diag, native["candidate_sha256"], sha(attempt)) | {
        "required_tests": len(required),
        "parsed_tests": 0,
        "required_tests_passed": 0,
        "missing_required_tests": len(required),
        "grade_reused": False,
    }
    panel = record | {
        "status": "SCORED_FIXED_RETRY_MIDPOINT_PANEL",
        "error": None,
        "strict_census_eligible": False,
        "original_attempt_sha256": sha(attempt),
        "amendment_sha256": EXPECTED,
        "approval_sha256": sha(APPROVAL),
        "diagnostic_audit_sha256": sha(AUDITS / diag),
        "checked_at_utc": base.now(),
        "model_calls_added": 0,
        "rows": [
            *(row | {"strict_census_eligible": False} for row in record["rows"]),
            action
            | grade
            | {"native_suffix": native, "native_usage": usage, "control_reused": False},
        ],
    }
    return branch, grade, panel


def run(check: bool) -> None:
    root, baseline_result = baseline()
    branch, grade, panel = midpoint()
    outputs = {
        BASELINE: baseline_result,
        root / "offline_grade.json": baseline_result,
        MIDPOINT: panel,
        branch / "offline_grade.json": grade,
    }
    if not check:
        if any(path.exists() for path in outputs):
            raise ValueError("Preserve previously generated acceptance records")
        for path, result in outputs.items():
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
    print("PASS: position 15 native baseline and position 14 midpoint, zero model calls")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
