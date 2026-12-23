"""Run the next three screened baselines on one loaded native model server."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_scientific_pilot as runtime
from scripts.continue_rq3_v2_baselines import SCOPE_HOLD, check_predecessor
from scripts.run_full_study import resolve_model_source
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage

ROOT = Path("artifacts/private/rq3_v2/native_tranche_v1")
FREEZE = ROOT / "freeze.json"
SCRIPT = Path("scripts/run_rq3_v2_native_tranche.py")
WSL = ["wsl.exe", "-d", base.DISTRO, "--exec"]


def freeze() -> str:
    frozen_sha = base.digest(base.FROZEN.read_bytes())
    frozen = base.read(base.FROZEN)
    order = frozen["task_order"]
    hold = base.read(SCOPE_HOLD)
    for instance in order[:5]:
        if instance == hold["instance_id"]:
            continue
        check_predecessor(base.ROOT / instance)
    selected = []
    inputs = [
        SCRIPT,
        base.FROZEN,
        base.COHORT,
        SCOPE_HOLD,
        Path("scripts/continue_rq3_v2_baselines.py"),
        Path("scripts/verify_rq3_v2_cohort_image.py"),
        Path("scripts/serve_local_openai.py"),
        Path("scripts/run_scientific_pilot.py"),
    ]
    for instance in order[5:8]:
        _, task, prompt = base.exact_inputs(instance, frozen_sha)
        if (base.ROOT / instance).exists():
            raise ValueError("A scheduled task already has a receipt or an incomplete attempt")
        selected.append(
            {
                "instance_id": instance,
                "image": f"{base.REPOSITORY}@{task['image_digest']}",
                "image_bytes": task["compressed_layer_bytes"],
                "base_commit": task["base_commit"],
            }
        )
        inputs.append(prompt)
    ROOT.mkdir(parents=True, exist_ok=False)
    base.write_json(
        FREEZE,
        {
            "status": "FROZEN_NATIVE_TRANCHE_V1",
            "frozen_at_utc": base.now(),
            "baseline_freeze_sha256": frozen_sha,
            "tasks": selected,
            "runner_model_reloads": 1,
            "task_boundaries": "Retain a separate request log and complete grading for each task.",
            "scientific_parameters_changed": False,
            "input_sha256": {p.as_posix(): base.digest(p.read_bytes()) for p in inputs},
        },
    )
    return base.digest(FREEZE.read_bytes())


def load(expected: str) -> dict:
    if base.digest(FREEZE.read_bytes()) != expected:
        raise ValueError("Expected the exact native tranche freeze")
    plan = base.read(FREEZE)
    if plan["status"] != "FROZEN_NATIVE_TRANCHE_V1" or any(
        base.digest(Path(p).read_bytes()) != h for p, h in plan["input_sha256"].items()
    ):
        raise ValueError("Frozen native tranche inputs changed")
    return plan


def check_hardlinks() -> None:
    with TemporaryDirectory(dir=ROOT) as folder:
        known, test = Path(folder) / "known", Path(folder) / "test"
        known.write_bytes(b"start")
        os.link(known, test)
        subprocess.run(
            [*WSL, "tee", "-a", runtime._wsl_path(known)],
            input=b"-end", check=True, capture_output=True, timeout=30,
        )
        known.unlink()
        if test.read_bytes() != b"start-end":
            raise ValueError("Per-task native request log did not preserve its bytes")


def verify_image(task: dict) -> Path:
    instance = task["instance_id"]
    free = (
        subprocess.run(
            [*WSL, "df", "-B1", "--output=avail", "/"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    if int(free.strip()) < task["image_bytes"]:
        raise RuntimeError("WSL free space is below the task's compressed image size")
    log_path = ROOT / f"{instance}.image_acquisition.log"
    with log_path.open("xb") as logs:
        available = subprocess.run(
            [*WSL, "docker", "image", "inspect", task["image"]],
            check=False,
            timeout=45,
            capture_output=True,
        )
        if available.returncode:
            subprocess.run(
                [*WSL, "docker", "pull", "--platform", "linux/amd64", task["image"]],
                check=True,
                timeout=600,
                stdout=logs,
                stderr=subprocess.STDOUT,
            )
    receipt = ROOT / f"{instance}.image.json"
    subprocess.run(
        [
            "wsl.exe",
            "-d",
            base.DISTRO,
            "--cd",
            runtime._wsl_path(Path.cwd()),
            ".venv-agents-wsl/bin/python",
            "-m",
            "scripts.verify_rq3_v2_cohort_image",
            instance,
            "--out",
            receipt.as_posix(),
        ],
        check=True,
        timeout=90,
        capture_output=True,
    )
    data = base.read(receipt)
    if (
        data["status"] != "PASS_CACHED_COHORT_IMAGE_ONLY"
        or data["image"] != task["image"]
        or data["base_commit"] != task["base_commit"]
    ):
        raise ValueError("Downloaded image differs from the selected frozen task")
    return receipt


def stop_native_server(process, pid_path: Path, shared: Path) -> None:
    if process.poll() is None and pid_path.is_file():
        pid = pid_path.read_text(encoding="utf-8").strip()
        if pid.isascii() and pid.isdecimal():
            owner = subprocess.run(
                [*WSL, "ps", "-p", pid, "-o", "args="],
                timeout=15,
                check=False,
                text=True,
                capture_output=True,
            )
            if (
                owner.returncode == 0
                and "scripts/serve_local_openai.py" in owner.stdout
                and runtime._wsl_path(shared) in owner.stdout
            ):
                subprocess.run([*WSL, "kill", "-TERM", pid], timeout=15, check=False)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=15)


def run_task(task: dict, expected: str, shared: Path, image_receipt: Path) -> dict:
    instance = task["instance_id"]
    base.exact_inputs(instance, expected)
    out = base.ROOT / instance
    out.mkdir(exist_ok=False)
    task_server = out / "server"
    task_server.mkdir()
    log = task_server / shared.name
    result = {"status": "UNSCORED_BASELINE_ATTEMPT", "study_cells": 0}
    try:
        shared.touch(exist_ok=False)
        os.link(shared, log)
        if not shared.samefile(log):
            raise ValueError("Task-specific request log is not attached to the owned server")
        base.wsl("worker", instance, expected)
        result.update(base.measure(instance, expected))
        shared.unlink()
        base.wsl("grade", instance, expected)
        result.update(
            status="SCORED_FROZEN_BASELINE",
            study_cells=1,
            native=base.read(out / "native_receipt.json"),
            resolved=base.read(out / "offline_grade.json")["resolved"],
        )
    except (
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
        httpx.HTTPError,
        subprocess.SubprocessError,
    ) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    if log.is_file():
        result.setdefault("usage_including_probes", request_log_usage(log))
        result["request_log_sha256"] = base.digest(log.read_bytes())
    result.update(
        instance_id=instance,
        policy="always_continue",
        added_budget=0,
        freeze_sha256=expected,
        image_receipt_sha256=base.digest(image_receipt.read_bytes()),
        completed_at_utc=base.now(),
    )
    base.write_json(out / "acceptance.json", result)
    return result


def execute(expected: str) -> dict:
    plan = load(expected)
    if (ROOT / "acceptance.json").exists():
        raise ValueError("Tranche already has a terminal receipt")
    if any((base.ROOT / task["instance_id"]).exists() for task in plan["tasks"]):
        raise ValueError("An earlier receipt or incomplete attempt must be preserved")
    check_hardlinks()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", base.PORT))
    expected_baseline = plan["baseline_freeze_sha256"]
    frozen = base.read(base.FROZEN)
    model = load_yaml("configs/models.yaml")["local_models"][base.MODEL_KEY]
    if model["revision"] != base.REVISION or model["model_id"] != base.MODEL:
        raise ValueError("Unexpected model identity")
    source = resolve_model_source(
        base.MODEL_KEY,
        model,
        base.read(Path("artifacts/local_models.json")),
        base.read(Path("artifacts/model_access_manifest.json")),
        runtime._wsl_path,
    )
    server = ROOT / "server"
    shared = server / f"{base.MODEL_KEY}.requests.jsonl"
    results = []
    error = None
    try:
        first_image = verify_image(plan["tasks"][0])
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=Path.cwd(),
                distribution=base.DISTRO,
                model_key=base.MODEL_KEY,
                served_model_name=base.MODEL,
                model_snapshot=source,
                port=base.PORT,
                context_tokens=base.CONTEXT,
                stack=stack,
                server_root=server,
                record_token_uncertainty=True,
                uncertainty_samples=frozen["samples_per_probe"],
            )
            try:
                runtime._wait_for_model(
                    f"http://127.0.0.1:{base.PORT}/v1", base.MODEL, process, 360
                )
                for i, task in enumerate(plan["tasks"]):
                    image = first_image if i == 0 else verify_image(task)
                    result = run_task(task, expected_baseline, shared, image)
                    results.append(result)
                    if result["status"] != "SCORED_FROZEN_BASELINE":
                        break
            finally:
                stop_native_server(process, pid, shared)
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    scored = sum(r["study_cells"] for r in results)
    final = {
        "status": "SCORED_NATIVE_TRANCHE"
        if scored == len(plan["tasks"])
        else "PAUSED_NATIVE_TRANCHE",
        "manifest_sha256": expected,
        "completed_at_utc": base.now(),
        "error": error,
        "planned": len(plan["tasks"]),
        "scored": scored,
        "results": results,
    }
    base.write_json(ROOT / "acceptance.json", final)
    return final


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    if args.freeze:
        print(freeze())
    else:
        result = execute(args.execute)
        print(result["status"])
        raise SystemExit(int(result["status"] != "SCORED_NATIVE_TRANCHE"))
