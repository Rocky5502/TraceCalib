"""Execute fixed retry on two restored midpoint branches before native continuation."""

from __future__ import annotations

import argparse
import socket
import subprocess
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from scripts import run_rq3_v2_cohort_baseline as baseline
from scripts import run_rq3_v2_terminal_study as terminal
from scripts import run_scientific_pilot as runtime
from scripts.recover_rq3_v2_terminal_study import dispatch
from scripts.run_full_study import resolve_model_source
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage

SCRIPT = Path("scripts/run_rq3_v2_midpoint_actions.py")
RESTORE = Path("artifacts/audits/rq3_v2_first_midpoint_restore.json")


def freeze(instance: str) -> str:
    root = baseline.ROOT / instance
    state = root / "half_checkpoint.json"
    receipt = baseline.read(RESTORE)
    checkpoint = baseline.digest(state.read_bytes())
    decisions_path = root / "policy_decisions.json"
    cells = [
        row for row in baseline.read(decisions_path)["cells"] if row["policy_name"] == "fixed_retry"
    ]
    if (
        receipt["instance_id"] != instance
        or receipt["status"] != "PASS_ACTUAL_MIDPOINT_RESTORE_AND_USAGE"
        or receipt["matched_checkpoint_sha256"] != checkpoint
        or {row["budget_completion_tokens"] for row in cells} != {0, 512, 1024}
        or any(row["checkpoint"] != 0.5 or row["checkpoint_sha256"] != checkpoint for row in cells)
        or any(row["directive"]["action"] != "fixed_retry" for row in cells)
    ):
        raise ValueError("Fixed retry differs from the approved midpoint scope")
    inputs = (
        SCRIPT,
        RESTORE,
        state,
        decisions_path,
        baseline.FROZEN,
        baseline.APPROVAL,
        Path("scripts/run_rq3_v2_terminal_study.py"),
        Path("scripts/recover_rq3_v2_terminal_study.py"),
        Path("scripts/serve_rq3_single_action.py"),
        Path("src/tracecalib/control/rq3_action_recovery.py"),
    )
    path = root / "mid_actions_freeze.json"
    baseline.write_json(
        path,
        {
            "status": "FROZEN_FIXED_RETRY_STRUCTURED_BRANCHES",
            "instance_id": instance,
            "frozen_at_utc": baseline.now(),
            "checkpoint_sha256": checkpoint,
            "remaining_native_calls": receipt["remaining_native_calls"],
            "remaining_native_wall_seconds": receipt["remaining_native_wall_seconds"],
            "seed": baseline.read(baseline.FROZEN)["seed"],
            "cells": cells,
            "request_reservation": asdict(terminal.REQUEST),
            "action_wall_seconds": 10,
            "budget_zero": "Inherit the verified matched control without intervention.",
            "continuation": (
                "Preserve the prefix and native counters. Admit at most one extra shell action. "
                "Append its bounded observation to the resumed native transcript. Record all "
                "structured request and action costs separately from the remaining native calls."
            ),
            "input_sha256": {p.as_posix(): baseline.digest(p.read_bytes()) for p in inputs},
        },
    )
    return baseline.digest(path.read_bytes())


def load(instance: str, expected: str) -> dict:
    path = baseline.ROOT / instance / "mid_actions_freeze.json"
    if baseline.digest(path.read_bytes()) != expected:
        raise ValueError("Unexpected fixed-retry execution freeze")
    manifest = baseline.read(path)
    if manifest["instance_id"] != instance or any(
        baseline.digest(Path(path).read_bytes()) != digest
        for path, digest in manifest["input_sha256"].items()
    ):
        raise ValueError("A frozen fixed-retry input changed")
    return manifest


def worker(instance: str, expected: str) -> None:
    root = baseline.ROOT / instance
    manifest = load(instance, expected)
    state = baseline.read(root / "half_checkpoint.json")
    out = root / "mid_actions"
    out.mkdir(exist_ok=False)
    generated = []
    with httpx.Client(timeout=120, trust_env=False) as client:
        for cell in manifest["cells"]:
            budget = cell["budget_completion_tokens"]
            if not budget:
                continue
            branch = out / str(budget)
            branch.mkdir()
            instruction = cell["directive"]["instruction"]
            user = {
                "role": "user",
                "content": (
                    instruction + "\nWork inside the current offline checkout. "
                    "Return one JSON object with the command field and no other fields."
                ),
            }
            chat = [*state["messages"], user]
            with ExitStack() as stack:
                cid = terminal.start_isolated(stack, state["image_id"])
                if terminal.docker("inspect", "--format", "{{.Image}}", cid) != state["image_id"]:
                    raise ValueError("Fixed retry did not restore the original midpoint image")
                action = terminal.request_action(client, chat, manifest, budget, branch)
                baseline.write_json(branch / "admission.json", asdict(action))
                if action.status in {
                    "UNSETTLED_USAGE",
                    "RESERVATION_EXCEEDED",
                    "INFRASTRUCTURE_STOP",
                }:
                    raise RuntimeError(f"Midpoint action requires reconciliation: {action.status}")
                image, messages, usage = state["image_id"], state["messages"], action.usage
                if action.command is not None:
                    code, elapsed = dispatch(
                        cid,
                        state["cwd"],
                        action.command,
                        branch,
                        manifest["action_wall_seconds"],
                    )
                    if action.usage.wall_seconds + elapsed > 260:
                        raise ValueError("Fixed retry crossed the frozen wall budget")
                    image = terminal.docker("commit", cid, timeout=180)
                    output = (branch / "public-action.log").read_text(
                        encoding="utf-8", errors="replace"
                    )
                    output = output.rsplit("\nTRACE_CALIB_SHELL_", maxsplit=1)[0]
                    assistant = {
                        "role": "assistant",
                        "content": f"```mswea_bash_command\n{action.command}\n```",
                        "extra": {"actions": [{"command": action.command}]},
                    }
                    observation = {
                        "role": "user",
                        "content": (
                            f"<returncode>{code}</returncode>\n"
                            f"<output>\n{output[-5000:]}</output>"
                        ),
                        "extra": {"returncode": code, "midpoint_intervention": True},
                    }
                    messages = [*chat, assistant, observation]
                    usage = replace(
                        usage,
                        wall_seconds=usage.wall_seconds + elapsed,
                        tests=int(bool(baseline.PUBLIC_TEST.search(action.command))),
                    )
                baseline.write_json(
                    branch / "resume_state.json",
                    state | {"image_id": image, "messages": messages},
                )
                row = {
                    "budget_completion_tokens": budget,
                    "checkpoint_sha256": manifest["checkpoint_sha256"],
                    "status": action.status,
                    "usage": asdict(usage),
                    "model_calls": len(action.attempts),
                    "resume_sha256": baseline.digest((branch / "resume_state.json").read_bytes()),
                    "admitted_shell_action": action.command is not None,
                }
                baseline.write_json(branch / "receipt.json", row)
                generated.append(row)
    baseline.write_json(out / "prepared.json", {"branches": generated})


def execute(instance: str, expected: str) -> dict:
    load(instance, expected)
    root = baseline.ROOT / instance
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", baseline.PORT))
    server = root / "mid_actions_server"
    log = server / f"{baseline.MODEL_KEY}.requests.jsonl"
    result = {"status": "UNSCORED_MIDPOINT_ACTION_ATTEMPT"}
    try:
        model = load_yaml("configs/models.yaml")["local_models"][baseline.MODEL_KEY]
        if model["revision"] != baseline.REVISION or model["model_id"] != baseline.MODEL:
            raise ValueError("Fixed retry requires the frozen Mistral revision")
        snapshot = resolve_model_source(
            baseline.MODEL_KEY,
            model,
            baseline.read(Path("artifacts/local_models.json")),
            baseline.read(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = terminal.decoder.start_server(
                repository=Path.cwd(),
                distribution=baseline.DISTRO,
                model_key=baseline.MODEL_KEY,
                model_snapshot=snapshot,
                served_model_name=baseline.MODEL,
                port=baseline.PORT,
                context_tokens=baseline.CONTEXT,
                stack=stack,
                server_root=server,
            )
            try:
                runtime._wait_for_model(
                    f"http://127.0.0.1:{baseline.PORT}/v1",
                    baseline.MODEL,
                    process,
                    360,
                )
                with (root / "mid_actions_worker.log").open("xb") as out:
                    subprocess.run(
                        [
                            "wsl.exe",
                            "-d",
                            baseline.DISTRO,
                            "--cd",
                            runtime._wsl_path(Path.cwd()),
                            "env",
                            "PYTHONPATH=.:src:scripts",
                            ".venv-agents-wsl/bin/python",
                            "-m",
                            "scripts.run_rq3_v2_midpoint_actions",
                            "--worker",
                            instance,
                            "--expected",
                            expected,
                        ],
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=1000,
                    )
            finally:
                terminal.decoder.stop_server(process, pid, baseline.DISTRO, baseline.MODEL_KEY)
        rows = baseline.read(root / "mid_actions" / "prepared.json")["branches"]
        totals = request_log_usage(log)
        if (
            len(rows) != 2
            or totals["requests"] != sum(row["model_calls"] for row in rows)
            or any(
                totals[f"primary_{dimension}_tokens"]
                != sum(row["usage"][f"{dimension}_tokens"] for row in rows)
                for dimension in ("input", "output")
            )
        ):
            raise ValueError("Midpoint action usage did not reconcile")
        result = {"status": "PREPARED_FIXED_RETRY_NATIVE_SUFFIXES", "branches": rows}
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    if log.is_file():
        result["server_usage"] = request_log_usage(log)
    baseline.write_json(
        root / "mid_actions_acceptance.json",
        result
        | {
            "manifest_sha256": expected,
            "completed_at_utc": baseline.now(),
            "scored_cells": 0,
        },
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", metavar="INSTANCE")
    mode.add_argument("--execute", metavar="INSTANCE")
    mode.add_argument("--worker", metavar="INSTANCE")
    cli.add_argument("--expected")
    args = cli.parse_args()
    if args.freeze:
        print(freeze(args.freeze))
    elif args.worker:
        worker(args.worker, args.expected)
    else:
        result = execute(args.execute, args.expected)
        print(result["status"])
        raise SystemExit(int(result["status"] != "PREPARED_FIXED_RETRY_NATIVE_SUFFIXES"))
