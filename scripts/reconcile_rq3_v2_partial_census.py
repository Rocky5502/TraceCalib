"""Apply the approved partial required-test census rule to roster position 14."""

from __future__ import annotations

import re
from pathlib import Path

from scripts import run_rq3_v2_cohort_baseline as base
from scripts.reconcile_rq3_v2_collection_failure import AMENDMENT

DIR = Path("artifacts/protocol_amendments")
STEM = "rq3-v2-task-owned-partial-census-v1"
CANDIDATE = DIR / f"{STEM}.candidate.json"
APPROVAL = DIR / f"{STEM}.approved.json"
DIAGNOSTIC = Path("artifacts/audits/rq3_v2_roster14_partial_census_stop.json")
RECONCILED = Path("artifacts/audits/rq3_v2_roster14_partial_census_reconciled.json")
EXPECTED = "32f23ba65d4a09ec421f7c47a243ce7c8f2b4271eb930bbb62081dbd00f24bd0"


def sha(path: Path) -> str:
    return base.digest(path.read_bytes())


def statuses(path: Path) -> dict[str, str]:
    rows = base.read(path)["tests"]
    output = {row["name"]: row["status"] for row in rows}
    allowed = {"PASSED", "FAILED", "ERROR", "SKIPPED"}
    if len(output) != len(rows) or not set(output.values()) <= allowed:
        raise ValueError("The verifier contains duplicate or unsupported test statuses")
    return output


def reconcile() -> dict:
    from scripts.preflight_rq3_pro_v2_verifier import parse_required

    rule, approval, evidence = (base.read(path) for path in (CANDIDATE, APPROVAL, DIAGNOSTIC))
    case = rule["motivating_case"]
    if (
        sha(CANDIDATE) != EXPECTED
        or approval["status"] != "AUTHORIZED_OFFLINE_RECONCILIATION"
        or approval["candidate_sha256"] != EXPECTED
        or sha(AMENDMENT) != rule["existing_empty_patch_rule_sha256"]
        or sha(base.COHORT) != rule["cohort_sha256"]
        or sha(base.FROZEN) != rule["baseline_freeze_sha256"]
        or sha(DIAGNOSTIC) != case["diagnostic_sha256"]
    ):
        raise ValueError("Expected exact approved rule, study inputs and verified diagnostic")
    instance = base.read(base.FROZEN)["task_order"][case["roster_position"] - 1]
    _, task, prompt = base.exact_inputs(instance, rule["baseline_freeze_sha256"])
    root = base.ROOT / instance
    old, replay = root / "offline_verification", root / "offline_census_diagnostic"
    attempt = root / "acceptance.json"
    original = base.read(attempt)
    replay_receipt = root / "offline_census_diagnostic.json"
    recorded = base.read(replay_receipt)
    source = evidence["named_missing_task_source"]
    test_file = evidence["missing_test_file"]
    image = f"{base.REPOSITORY}@{task['image_digest']}"
    if (
        instance != evidence["instance_id"]
        or image != evidence["image"]
        or task["base_commit"] != evidence["base_commit"]
        or source not in prompt.read_text(encoding="utf-8")
        or evidence["pristine_interpreter_and_owning_package_check"] != "PASS"
        or original["status"] != "UNSCORED_BASELINE_ATTEMPT"
        or sha(attempt) != evidence["original_attempt_sha256"]
        or sha(replay_receipt) != evidence["fresh_diagnostic_sha256"]
        or (root / "candidate.diff").read_bytes() != b""
        or (old / "candidate.diff").read_bytes() != b""
        or recorded["model_calls"] != 0
        or any((d / "reward.txt").read_text().strip() != "0" for d in (old, replay))
    ):
        raise ValueError("Original and independently reproduced offline evidence must agree")
    entries = base.read(base.VERIFIERS)["entries"][instance]
    if any(sha(d / n) != row["sha256"] for d in (old, replay) for n, row in entries.items()):
        raise ValueError("Pinned verifier assets changed")
    if any(sha(replay / n) != expected for n, expected in recorded["artifacts"].items()):
        raise ValueError("Independent verifier output changed")
    cfg = base.read(replay / "tests/config.json")
    required = parse_required(cfg, "fail_to_pass") | parse_required(cfg, "pass_to_pass")
    seen = statuses(replay / "output.json")
    missing = required - seen.keys()
    observed = {name: seen[name] for name in required & seen.keys()}
    stdout = (replay / "run-script-stdout.txt").read_text()
    module = source.removesuffix(".py").replace("/", ".")
    errors = re.findall(r"(?m)^E\s{3}([^\r\n]+)$", stdout)
    if (
        seen != statuses(old / "output.json")
        or (len(required), len(observed), len(missing))
        != (case["required"], case["observed"], case["missing"])
        or {name.split("::")[0] for name in missing} != {test_file}
        or f"ERROR {test_file}" not in stdout
        or errors != [f"ModuleNotFoundError: No module named '{module}'"]
        or re.findall(r"(?m)^RESULT: (.*)$", (replay / "verifier.log").read_text()) != ["FAILED"]
    ):
        raise ValueError(
            "Missing tests are not fully explained by the one approved collection error"
        )
    native = base.read(root / "native_receipt.json")
    if (
        native["trajectory_sha256"] != sha(root / "native_trajectory.json")
        or native["candidate_sha256"] != sha(root / "candidate.diff")
        or original["features_sha256"] != sha(root / "terminal_features.json")
    ):
        raise ValueError("Original trajectory, candidate or features changed")
    result = original | {
        "status": "SCORED_FROZEN_BASELINE",
        "classification": rule["eligible_outcome"],
        "study_cells": 1,
        "resolved": False,
        "reward": 0,
        "strict_census_eligible": False,
        "required_tests": len(required),
        "parsed_tests": len(observed),
        "required_tests_passed": sum(status == "PASSED" for status in observed.values()),
        "missing_required_tests": len(missing),
        "missing_statuses_imputed": False,
        "candidate_sha256": native["candidate_sha256"],
        "native": native,
        "original_attempt_sha256": sha(attempt),
        "amendment_sha256": EXPECTED,
        "approval_sha256": sha(APPROVAL),
        "diagnostic_audit_sha256": sha(DIAGNOSTIC),
        "checked_at_utc": base.now(),
        "model_calls_added": 0,
        "half_checkpoint_sha256": sha(root / "half_checkpoint.json"),
        "terminal_checkpoint_sha256": sha(root / "terminal_checkpoint.json"),
    }
    result.pop("error", None)
    if RECONCILED.exists() or (root / "offline_grade.json").exists():
        raise ValueError("Preserve previously reconciled records")
    base.write_json(RECONCILED, result)
    with (root / "offline_grade.json").open("xb") as cache:
        cache.write(RECONCILED.read_bytes())
    return result


if __name__ == "__main__":
    print(reconcile()["classification"], flush=True)
