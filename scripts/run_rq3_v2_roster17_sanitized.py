"""Execute the frozen position-17 baseline with approved capsule hygiene."""

from __future__ import annotations

import argparse
import subprocess
from contextlib import contextmanager
from pathlib import Path

from scripts import grade_rq3_v2_candidate as grader
from scripts import rq3_v2_roster17_sanitation as hygiene
from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_native_tranche as runner

FIRST = runner.ROOT.with_name("native_tranche_roster17_sanitized")
ROOT = runner.ROOT.with_name("native_tranche_roster17_sanitized_retry")
FREEZE = ROOT / "freeze.json"
SCRIPT = Path("scripts/run_rq3_v2_roster17_sanitized.py")


def inputs() -> tuple[dict, dict, dict]:
    candidate, _, task = hygiene.scope()
    gate = base.read(hygiene.RECEIPT)
    if (
        gate["status"] != "PASS_SANITIZED_PRISTINE_FULL_CENSUS"
        or gate["candidate_sha256"] != hygiene.EXPECTED
        or gate["authorization_sha256"] != hygiene.sha(hygiene.APPROVAL)
        or gate["image"] != candidate["image"]
        or gate["base_commit"] != candidate["base_commit"]
        or gate["model_calls"]
        or gate["study_cells"]
    ):
        raise ValueError("The authorized pristine full-census gate did not pass")
    for name, expected in gate["pristine"]["offline_artifact_sha256"].items():
        if hygiene.sha(hygiene.OUT / "pristine" / name) != expected:
            raise ValueError("Preserved pristine verifier evidence changed")
    return candidate, task, gate


def freeze() -> str:
    _, task, _ = inputs()
    if (base.ROOT / task["instance_id"]).exists():
        raise ValueError("An existing baseline or attempt is immutable")
    earlier = base.read(FIRST / "acceptance.json")
    if (
        earlier["status"] != "PAUSED_NATIVE_TRANCHE"
        or earlier["results"]
        or earlier["scored"]
        or "TimeoutExpired" not in earlier["error"]
        or (FIRST / "server").exists()
    ):
        raise ValueError("Only the documented pre-inference transport stop may be retried")
    ROOT.mkdir(exist_ok=False)
    sources = (
        SCRIPT,
        Path(hygiene.__file__).resolve().relative_to(Path.cwd()),
        FIRST / "acceptance.json",
        hygiene.CANDIDATE,
        hygiene.APPROVAL,
        hygiene.ORIGINAL,
        hygiene.RECEIPT,
        base.FROZEN,
        base.COHORT,
        base.VERIFIERS,
        runner.SCRIPT,
    )
    base.write_json(
        FREEZE,
        {
            "status": "FROZEN_NATIVE_TRANCHE_V1",
            "scope": "Authorized position-17 sanitized baseline only",
            "baseline_freeze_sha256": hygiene.sha(base.FROZEN),
            "tasks": [
                {
                    "instance_id": task["instance_id"],
                    "image": task["image"],
                    "base_commit": task["base_commit"],
                    "image_bytes": task["compressed_layer_bytes"],
                }
            ],
            "input_sha256": {path.as_posix(): hygiene.sha(path) for path in sources},
            "created_at_utc": base.now(),
        },
    )
    return hygiene.sha(FREEZE)


@contextmanager
def guarded_capsules(candidate: dict, gate: dict):
    native, offline = base.launch_capsule, grader.start_isolated

    def verify(cid: str, image: str) -> str:
        if hygiene.clean(cid, image, candidate) != gate["daemon_image_id"]:
            raise ValueError("New disposable capsule differs from the sanitized pristine gate")
        return cid

    def guarded_native(stack, image, wall_cap):
        if image != candidate["image"]:
            raise ValueError("This baseline worker accepts only the position-17 image")
        return verify(native(stack, image, wall_cap), image)

    def guarded_offline(stack, image):
        if image != candidate["image"]:
            raise ValueError("This grader accepts only the position-17 image")
        return verify(offline(stack, image), image)

    base.launch_capsule, grader.start_isolated = guarded_native, guarded_offline
    try:
        yield
    finally:
        base.launch_capsule, grader.start_isolated = native, offline


def child(phase: str, expected: str) -> None:
    candidate, task, gate = inputs()
    if hygiene.sha(FREEZE) != expected or any(
        hygiene.sha(Path(path)) != sha for path, sha in base.read(FREEZE)["input_sha256"].items()
    ):
        raise ValueError("Child process must use the exact authorized launch freeze")
    with guarded_capsules(candidate, gate):
        run = base.worker if phase == "worker" else base.grade
        run(task["instance_id"], candidate["baseline_freeze_sha256"])


def execute(expected: str) -> dict:
    candidate, task, gate = inputs()
    runner.ROOT, runner.FREEZE = ROOT, FREEZE
    runner.load(expected)

    def check_image(selected: dict) -> Path:
        if (
            selected["instance_id"] != task["instance_id"]
            or selected["image"] != gate["image"]
            or selected["base_commit"] != gate["base_commit"]
            or subprocess.check_output(
                [
                    *runner.WSL,
                    "docker",
                    "image",
                    "inspect",
                    candidate["image"],
                    "--format",
                    "{{.Id}}",
                ],
                text=True,
                timeout=45,
            ).strip()
            != gate["daemon_image_id"]
        ):
            raise ValueError("The preflight receipt no longer matches the sanitized image scope")
        return hygiene.RECEIPT

    def wsl(phase: str, instance: str, expected_base: str) -> None:
        if (
            phase not in {"worker", "grade"}
            or instance != task["instance_id"]
            or expected_base != candidate["baseline_freeze_sha256"]
        ):
            raise ValueError("This recovery launcher accepts only the authorized baseline")
        with (base.ROOT / instance / f"{phase}.log").open("xb") as log:
            subprocess.run(
                [
                    "wsl.exe",
                    "-d",
                    base.DISTRO,
                    "--cd",
                    base.runtime._wsl_path(Path.cwd()),
                    "env",
                    "PYTHONPATH=.:src:scripts:external/mini-swe-agent/src",
                    "MSWEA_SILENT_STARTUP=1",
                    "MSWEA_GLOBAL_CONFIG_DIR=/tmp/tracecalib-rq3-v2-no-provider",
                    "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1",
                    "LITELLM_LOCAL_MODEL_COST_MAP=True",
                    ".venv-agents-wsl/bin/python",
                    "-m",
                    "scripts.run_rq3_v2_roster17_sanitized",
                    f"--{phase}",
                    expected,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1540,
            )

    runner.verify_image, base.wsl = check_image, wsl
    return runner.execute(expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    mode.add_argument("--worker", metavar="SHA256")
    mode.add_argument("--grade", metavar="SHA256")
    args = cli.parse_args()
    if args.freeze:
        print(freeze(), flush=True)
    elif args.execute:
        result = execute(args.execute)
        print(result["status"], flush=True)
        raise SystemExit(int(result["status"] != "SCORED_NATIVE_TRANCHE"))
    else:
        child("worker" if args.worker else "grade", args.worker or args.grade)
