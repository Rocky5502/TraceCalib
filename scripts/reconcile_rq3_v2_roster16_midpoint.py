"""Reconcile exactly the two authorized position-16 midpoint treatments offline."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from scripts import finish_rq3_v2_midpoint as finish
from scripts import run_rq3_v2_cohort_baseline as base
from scripts.preflight_rq3_pro_v2_verifier import parse_required
from scripts.reconcile_rq3_v2_partial_census import statuses
from scripts.run_rq3_v2_midpoint_windows_paths import extended
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.instrumentation.uncertainty import request_log_usage

DIR = Path("artifacts/protocol_amendments")
STEM = "rq3-v2-roster16-dual-removed-symbols-v1"
CANDIDATE = DIR / f"{STEM}.candidate.json"
APPROVAL = DIR / f"{STEM}.approved.json"
EXPECTED = "6b74eb653df56cb38952944f4831504a340dd5a45f0b5c3c604f9976adacf05a"
EVIDENCE = Path("artifacts/audits/rq3_v2_roster16_midpoint_census_stop.json")
OUT = Path("artifacts/audits/rq3_v2_roster16_midpoint_reconciled.json")


def io_path(path: Path) -> Path:
    return extended(path) if sys.platform == "win32" else path


def sha(path: Path) -> str:
    return base.digest(io_path(path).read_bytes())


def check_hashes(root: Path, hashes: dict[str, str]) -> None:
    if any(sha(root / name) != h for name, h in hashes.items()):
        raise ValueError("Preserved verifier or collection evidence changed")


def census(root: Path) -> dict:
    return statuses(io_path(root / "output.json"))


def reconcile() -> dict:
    candidate, approval, audit = (base.read(p) for p in (CANDIDATE, APPROVAL, EVIDENCE))
    if (
        sha(CANDIDATE) != EXPECTED
        or approval["candidate_sha256"] != EXPECTED
        or approval["status"] != "AUTHORIZED_OFFLINE_RECONCILIATION"
        or candidate["evidence_sha256"] != sha(EVIDENCE)
        or sha(base.COHORT) != candidate["cohort_sha256"]
        or sha(base.FROZEN) != candidate["baseline_freeze_sha256"]
        or candidate["eligible_reward"] != 0
        or candidate["strict_census_eligible"]
    ):
        raise ValueError("Exact frozen approval and diagnostic required")
    instance = base.read(base.FROZEN)["task_order"][15]
    frozen, task, prompt = base.exact_inputs(instance, candidate["baseline_freeze_sha256"])
    root = base.ROOT / instance
    out = root / "mid_finish"
    earlier = out / "acceptance.json"
    prior = base.read(earlier)
    _, plan = finish.load(instance, prior["manifest_sha256"])
    comparison_path = out / "offline_census_comparison/comparison.json"
    replay = comparison_path.parent
    comparison = base.read(io_path(comparison_path))
    old_grade = out / "512/grade"
    control_path = root / "mid_control/acceptance.json"
    control = base.read(control_path)
    control_grade_path = root / "mid_control/offline_grade.json"
    control_grade = base.read(control_grade_path)
    image = f"{base.REPOSITORY}@{task['image_digest']}"
    patch = candidate["candidate_sha256"]
    if (
        prior["status"] != "UNSCORED_FIXED_RETRY_CONTINUATION"
        or sha(earlier) != audit["private_panel_sha256"]
        or control["status"] != "SCORED_MIDPOINT_CONTROL"
        or len(prior["rows"]) != 1
        or prior["rows"][0]["budget_completion_tokens"] != 0
        or not prior["rows"][0]["control_reused"]
        or control["resolved"] != control_grade["resolved"]
        or control["resolved"] != prior["rows"][0]["resolved"]
        or sha(comparison_path) != audit["offline_comparison_sha256"]
        or comparison["private_panel_sha256"] != sha(earlier)
        or comparison["model_calls"]
        or comparison["instance_id"] != instance
        or comparison["prompt_sha256"] != sha(prompt)
        or comparison["image"] != image
        or comparison["base_commit"] != task["base_commit"]
        or comparison["branches"] != audit["independent_native_receipts"]
        or comparison["candidate_sha256"] != patch
        or audit["candidate_sha256"] != patch
        or sha(old_grade / "candidate.diff") != patch
    ):
        raise ValueError("Original matched panel does not agree with the independent replay")
    check_hashes(
        old_grade,
        {
            name: row["sha256"]
            for name, row in base.read(base.VERIFIERS)["entries"][instance].items()
        },
    )
    for mode in ("candidate", "pristine"):
        check_hashes(replay / mode, comparison["counts"][mode]["hashes"])
    config = base.read(io_path(old_grade / "tests/config.json"))
    required = parse_required(config, "fail_to_pass") | parse_required(config, "pass_to_pass")
    seen = census(replay / "candidate")
    missing = required - seen.keys()
    stdout = io_path(replay / "candidate/run-script-stdout.txt").read_text(encoding="utf-8")
    source = "openlibrary/core/models.py"
    original_patch = io_path(old_grade / "candidate.diff").read_text(encoding="utf-8")
    sections = [
        part
        for part in original_patch.split("diff --git ")
        if part.startswith(f"a/{source} b/{source}\n")
    ]
    cause_files = {
        "openlibrary/tests/core/test_models.py",
        "openlibrary/plugins/upstream/tests/test_models.py",
    }
    if (
        len(required) != 14
        or len(missing) != 13
        or len(sections) != 1
        or any(
            not re.search(rf"(?m)^-class {name}\b", sections[0]) for name in ("Edition", "Image")
        )
        or seen != census(old_grade)
        or seen != {"openlibrary/tests/core/lists/test_model.py::TestList::test_owner": "FAILED"}
        or not required <= census(replay / "pristine").keys()
        or {name.split("::")[0] for name in missing} != cause_files
        or set(re.findall(r"(?m)^ERROR (\S+)", stdout)) != cause_files
        or re.findall(r"(?m)^E {3}(\S[^\n]*)$", stdout)
        != [
            "AttributeError: module 'openlibrary.core.models' has no attribute 'Edition'",
            "ImportError: cannot import name 'Image' from 'openlibrary.core.models' "
            "(/app/openlibrary/core/models.py)",
            "AttributeError: module 'openlibrary.core.lists.model' "
            "has no attribute 'register_models'",
        ]
        or any(
            io_path(folder / "reward.txt").read_text().strip() != "0"
            for folder in (old_grade, replay / "candidate")
        )
    ):
        raise ValueError(
            "The two exact candidate-caused collection failures must explain all missing rows"
        )

    rows = [
        prior["rows"][0]
        | {
            "strict_census_eligible": control_grade.get("strict_census_eligible", True),
            "offline_grade_sha256": sha(control_grade_path),
        }
    ]
    for branch, evidence in zip(plan["branches"], comparison["branches"], strict=True):
        budget = branch["budget_completion_tokens"]
        if budget != evidence["budget"] or not branch["admitted_shell_action"]:
            raise ValueError("The two authorized original action budgets must match")
        folder = out / str(budget)
        trajectory, log, native_path = (
            folder / n
            for n in (
                "trajectory.json",
                "suffix_requests.jsonl",
                "native_suffix.json",
            )
        )
        native = base.read(native_path)
        usage = request_log_usage(io_path(log))
        messages = base.read(trajectory)["messages"]
        resume = root / "mid_actions" / str(budget) / "resume_state.json"
        prefix = base.read(resume)["messages"]
        if (
            sha(native_path) != evidence["native_sha256"]
            or sha(trajectory) != evidence["trajectory_sha256"]
            or sha(log) != evidence["request_log_sha256"]
            or sha(resume) != branch["resume_sha256"]
            or messages[: native["prefix_messages"]] != prefix
            or native["candidate_sha256"] != patch
            or sha(folder / "candidate.diff") != patch
            or usage != evidence["native_usage"]
            or usage["requests"] != native["completed_native_calls"]
        ):
            raise ValueError(
                "Native receipt, trajectory and original matched checkpoint must agree"
            )
        adapter = MiniSweAgentAdapter(
            AdapterContext(
                f"{instance}-fixed-{budget}",
                instance,
                task["repo"],
                "mini_swe_agent",
                base.MODEL,
                "local_transformers",
                frozen["seed"],
            )
        )
        verify_native_receipts(
            adapter.normalize_messages(recover_format_rejections(messages[len(prefix) :])),
            io_path(log),
            usage["requests"],
        )
        rows.append(
            branch
            | {
                "native_suffix": native,
                "native_usage": usage,
                "resolved": False,
                "control_reused": False,
                "strict_census_eligible": False,
                "required_tests": 14,
                "observed_required_status_counts": {"FAILED": 1},
                "missing_required_tests": 13,
                "missing_statuses_imputed": False,
            }
        )
    result = {
        "status": "SCORED_FIXED_RETRY_MIDPOINT_PANEL",
        "classification": "TREATMENTS_VALID_AGENT_UNRESOLVED_APPROVED_OFFLINE",
        "roster_position": 16,
        "instance_id": instance,
        "rows": rows,
        "model_calls_added": 0,
        "checked_at_utc": base.now(),
        "original_attempt_sha256": sha(earlier),
        "approval_sha256": sha(APPROVAL),
        "amendment_sha256": EXPECTED,
        "evidence_sha256": sha(EVIDENCE),
        "comparison_sha256": sha(comparison_path),
        "candidate_sha256": patch,
        "control_sha256": sha(control_path),
        "manifest_sha256": prior["manifest_sha256"],
        "strict_census_eligible": False,
    }
    if OUT.exists() or (out / "acceptance.reconciled.json").exists():
        raise ValueError("Preserve the existing additive decision")
    base.write_json(out / "acceptance.reconciled.json", result)
    base.write_json(OUT, result)
    return result


if __name__ == "__main__":
    print(reconcile()["status"], flush=True)
