"""Run the authorized RQ3 position 19 preflight and retain strict candidate grading."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from contextlib import ExitStack
from pathlib import Path
from shutil import disk_usage

from scripts import grade_rq3_v2_candidate as grader
from scripts import rq3_v2_roster19_sanitation as sanitation
from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_native_tranche as runner
from scripts.preflight_rq3_pro_v2_checkpoint import docker, start_isolated
from scripts.preflight_rq3_pro_v2_verifier import parse_required
from scripts.rq3_v2_roster17_sanitation import clean
from scripts.run_rq3_v2_roster17_sanitized import guarded_capsules

STEM = "rq3-v2-roster19-task-symbol-pristine-preflight-v1"
CANDIDATE = sanitation.guard.AMENDMENTS / f"{STEM}.candidate.json"
APPROVAL = CANDIDATE.with_name(f"{STEM}.approved.json")
EXPECTED = "58a81c1f3fe326dcbbd5f292060228cd9679bd41149f8580482a0d415d7d7f71"
AUDITS = Path("artifacts/audits")
HOLD = AUDITS / "rq3_v2_roster19_pristine_census_hold.json"
DIAGNOSIS = AUDITS / "rq3_v2_roster19_missing_task_symbol_preflight.json"
GATE = AUDITS / "rq3_v2_roster19_task_symbol_preflight_rerun.json"
ROOT = base.ROOT.parent / "native_tranche_roster19_preflight"
REPLAY = ROOT.with_name("roster19_authorized_pristine_replay")
FREEZE = ROOT / "freeze.json"
SCRIPT = Path("scripts/run_rq3_v2_roster19_preflight.py")
sha = sanitation.sha


def scope() -> tuple[dict, dict]:
    original, _, task = sanitation.scope()
    candidate, approval = base.read(CANDIDATE), base.read(APPROVAL)
    bound = {
        "existing_approval_sha256": sanitation.APPROVAL,
        "existing_sanitation_candidate_sha256": sanitation.CANDIDATE,
        "pristine_hold_sha256": HOLD,
        "task_symbol_preflight_sha256": DIAGNOSIS,
    }
    if (
        sha(CANDIDATE) != EXPECTED
        or approval["candidate_sha256"] != EXPECTED
        or approval["status"] != "AUTHORIZED_POSITION_19_TASK_SYMBOL_PREFLIGHT_ONLY"
        or any(sha(path) != candidate[key] for key, path in bound.items())
        or any(original[key] != val for key, val in candidate["frozen_inputs"].items())
    ):
        raise ValueError("Exact approved position 19 and its frozen evidence are required")
    return original, task


def observed(path: Path) -> dict[str, str]:
    statuses = {}
    for row in base.read(path)["tests"]:
        name, status = row["name"], row["status"]
        if (
            not isinstance(name, str) or not name
            or name in statuses or status not in grader.STATUSES
        ):
            raise ValueError("Invalid or duplicate pristine test result")
        statuses[name] = status
    return statuses


def verify_replay(assets: Path) -> None:
    diagnosis = base.read(DIAGNOSIS)
    test_file = diagnosis["missing_required_file"]
    symbol = diagnosis["required_new_symbol"]
    module = diagnosis["existing_module"]
    config = base.read(assets / "tests/config.json")
    required = parse_required(config, "fail_to_pass") | parse_required(config, "pass_to_pass")
    old = sanitation.OUT / "diagnostic"
    for name, expected in base.read(HOLD)["repeated_pristine_verifier_sha256"].items():
        if sha(old / name) != expected:
            raise ValueError("Archived pristine diagnostic changed")
    historical = observed(old / "output.json")
    if observed(sanitation.OUT / "pristine" / "output.json") != historical:
        raise ValueError("The two preserved pristine censuses do not agree")
    new = observed(REPLAY / "pristine" / "output.json")
    absent = required.difference(new)
    if (
        len(required) != 81 or len(new) != 46 or new != historical or not new.keys() <= required
        or len(absent) != 35 or any(name.split("::", 1)[0] != test_file for name in absent)
        or (REPLAY / "pristine" / "reward.txt").read_text().strip() != "0"
    ):
        raise ValueError("Pristine test IDs, statuses, reward or missing-file scope changed")
    stdout = (REPLAY / "run-script-stdout.txt").read_text(encoding="utf-8")
    stderr = (REPLAY / "run-script-stderr.txt").read_text(encoding="utf-8")
    case = re.findall(r"^ERROR (.+)$", stdout, re.MULTILINE)
    exceptions = re.findall(r"^E\s+(.+)$", stdout, re.MULTILINE)
    fault = (
        f"ImportError: cannot import name '{symbol}' from '{module}' "
        "(/app/openlibrary/catalog/utils/__init__.py)"
    )
    summary = re.findall(r"^=+ (.+ error.+) =+$", stdout, re.MULTILINE)
    if stderr.strip() or case != [test_file] or exceptions != [fault] or len(summary) != 1:
        raise ValueError("Pristine collection reported a different or additional error")
    if not re.fullmatch(r"47 passed, \d+ warnings, 1 error in [0-9.]+s", summary[0]):
        raise ValueError("Pristine pytest reported additional failing or missing tests")


def preflight() -> dict:
    rule, task = scope()
    REPLAY.mkdir(exist_ok=False)
    patch = REPLAY / "empty.diff"
    patch.touch(exist_ok=False)
    assets = base.ROOT.parent / "cohort_verifiers" / task["instance_id"]
    entries = base.read(base.VERIFIERS)["entries"][task["instance_id"]]
    image_ids = []
    start = grader.start_isolated

    def capture(cid: str) -> None:
        for name in ("run-script-stdout.txt", "run-script-stderr.txt"):
            raw = docker("exec", cid, "cat", f"/logs/verifier/{name}")
            (REPLAY / name).write_text(raw + "\n", encoding="utf-8", newline="\n")

    def guarded(stack: ExitStack, image: str) -> str:
        cid = start_isolated(stack, image)
        image_ids.append(clean(cid, image, rule))
        health = (
            "import pytest; from openlibrary.catalog import utils; "
            "assert not hasattr(utils, 'get_missing_fields'); print('imports verified')"
        )
        if docker("exec", "-w", "/app", cid, "python", "-c", health) != "imports verified":
            raise ValueError("Pristine package or pytest import was not independently verified")
        stack.callback(capture, cid)
        return cid

    grader.start_isolated = guarded
    try:
        try:
            grader.grade_candidate(
                task, assets, {key: row["sha256"] for key, row in entries.items()}, patch,
                sha(patch), REPLAY / "pristine",
            )
        except ValueError as exc:
            if str(exc) != "Incomplete required-test census must be reconciled before scoring":
                raise
        else:
            raise ValueError("Expected the frozen pristine incomplete-census stop")
        verify_replay(assets)
    finally:
        grader.start_isolated = start
    if image_ids != [docker("image", "inspect", task["image"], "--format", "{{.Id}}")]:
        raise ValueError("Pristine image changed after the isolated replay")
    logs = [REPLAY / "pristine" / name for name in ("output.json", "reward.txt", "verifier.log")]
    logs.extend(REPLAY / name for name in ("run-script-stdout.txt", "run-script-stderr.txt"))
    result = {
        "status": "PASS_AUTHORIZED_POSITION_19_PRISTINE_PREFLIGHT",
        "amendment_sha256": EXPECTED,
        "approval_sha256": sha(APPROVAL),
        "image": task["image"],
        "base_commit": task["base_commit"],
        "daemon_image_id": image_ids[0],
        "required_tests": 81,
        "observed_pristine_tests": 46,
        "missing_pristine_tests": 35,
        "candidate_requires_complete_actual_census": True,
        "evidence_sha256": {path.as_posix(): sha(path) for path in logs},
        "model_calls": 0,
        "study_cells": 0,
        "checked_at_utc": base.now(),
    }
    with GATE.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def inputs() -> tuple[dict, dict, dict]:
    rule, task = scope()
    gate = base.read(GATE)
    if (
        gate["status"] != "PASS_AUTHORIZED_POSITION_19_PRISTINE_PREFLIGHT"
        or gate["amendment_sha256"] != EXPECTED
        or gate["approval_sha256"] != sha(APPROVAL)
        or gate["image"] != task["image"]
        or gate["base_commit"] != task["base_commit"]
        or gate["required_tests"] != 81
        or not gate["candidate_requires_complete_actual_census"]
        or gate["model_calls"] or gate["study_cells"]
        or any(sha(Path(p)) != expected for p, expected in gate["evidence_sha256"].items())
    ):
        raise ValueError("Exact authorized preflight and its pristine evidence required")
    return rule, task, gate


def freeze() -> str:
    _, task, _ = inputs()
    if (base.ROOT / task["instance_id"]).exists():
        raise ValueError("An earlier position 19 attempt must be preserved")
    _, _, prompt = base.exact_inputs(task["instance_id"], sha(base.FROZEN))
    sources = (
        SCRIPT, CANDIDATE, APPROVAL, GATE, HOLD, DIAGNOSIS, sanitation.CANDIDATE,
        sanitation.APPROVAL, sanitation.ORIGINAL, base.FROZEN, base.COHORT,
        base.VERIFIERS, prompt, runner.SCRIPT, *grader.DOCKER_INPUTS,
        Path("scripts/rq3_v2_roster17_sanitation.py"),
        Path("scripts/rq3_v2_roster19_sanitation.py"),
        Path("scripts/run_rq3_v2_roster17_sanitized.py"),
    )
    ROOT.mkdir(exist_ok=False)
    base.write_json(FREEZE, {
        "status": "FROZEN_NATIVE_TRANCHE_V1",
        "scope": "Authorized RQ3 position 19 baseline only with strict candidate grading",
        "baseline_freeze_sha256": sha(base.FROZEN),
        "tasks": [{
            key: task[key] for key in ("instance_id", "image", "base_commit")
        } | {"image_bytes": task["compressed_layer_bytes"]}],
        "input_sha256": {path.as_posix(): sha(path) for path in sources},
        "created_at_utc": base.now(),
    })
    return sha(FREEZE)


def child(phase: str, expected: str) -> None:
    rule, task, gate = inputs()
    runner.ROOT, runner.FREEZE = ROOT, FREEZE
    runner.load(expected)
    with guarded_capsules(rule, gate):
        run = base.worker if phase == "worker" else base.grade
        run(task["instance_id"], rule["baseline_freeze_sha256"])


def execute(expected: str) -> dict:
    rule, task, gate = inputs()
    runner.ROOT, runner.FREEZE = ROOT, FREEZE
    runner.load(expected)

    def check_image(selected: dict) -> Path:
        if disk_usage("C:/").free < 1 << 30:
            raise RuntimeError("Windows host lacks the reserved working space for the cached image")
        daemon_id = subprocess.check_output([
            *runner.WSL, "docker", "image", "inspect", task["image"], "--format", "{{.Id}}",
        ], text=True, timeout=45).strip()
        if (
            selected["instance_id"] != task["instance_id"] or selected["image"] != task["image"]
            or selected["base_commit"] != task["base_commit"]
            or daemon_id != gate["daemon_image_id"]
        ):
            raise ValueError("Cached image or checkout differs from authorized preflight")
        return GATE

    def wsl(phase: str, instance: str, expected_base: str) -> None:
        if (
            phase not in {"worker", "grade"} or instance != task["instance_id"]
            or expected_base != rule["baseline_freeze_sha256"]
        ):
            raise ValueError("Only the frozen position 19 baseline is eligible")
        command = [
            "wsl.exe", "-d", base.DISTRO, "--cd", base.runtime._wsl_path(Path.cwd()),
            "env", "PYTHONPATH=.:src:scripts:external/mini-swe-agent/src",
            "MSWEA_SILENT_STARTUP=1",
            "MSWEA_GLOBAL_CONFIG_DIR=/tmp/tracecalib-rq3-v2-no-provider",
            "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1", "LITELLM_LOCAL_MODEL_COST_MAP=True",
            ".venv-agents-wsl/bin/python", "-m", "scripts.run_rq3_v2_roster19_preflight",
            f"--{phase}", expected,
        ]
        with (base.ROOT / instance / f"{phase}.log").open("xb") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1540)

    runner.verify_image, base.wsl = check_image, wsl
    return runner.execute(expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    mode.add_argument("--worker", metavar="SHA256")
    mode.add_argument("--grade", metavar="SHA256")
    args = cli.parse_args()
    if args.preflight:
        print(preflight()["status"])
    elif args.freeze:
        print(freeze())
    elif args.execute:
        result = execute(args.execute)
        print(result["status"], flush=True)
        raise SystemExit(int(result["status"] != "SCORED_NATIVE_TRANCHE"))
    else:
        child("worker" if args.worker else "grade", args.worker or args.grade)
