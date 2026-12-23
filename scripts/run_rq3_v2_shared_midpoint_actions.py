"""Run the next two frozen midpoint action phases on one structured server."""

from __future__ import annotations

import argparse
import socket
import subprocess
from contextlib import ExitStack
from pathlib import Path

from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_midpoint_actions as actions
from scripts import run_rq3_v2_terminal_study as terminal
from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage

ROOT = Path("artifacts/private/rq3_v2/shared_midpoint_actions_02_05")
FREEZE = ROOT / "freeze.json"
SCRIPT = Path("scripts/run_rq3_v2_shared_midpoint_actions.py")


def freeze() -> str:
    order = base.read(base.FROZEN)["task_order"]
    bound = []
    files = [SCRIPT, base.FROZEN, base.APPROVAL, actions.SCRIPT, terminal.decoder.CONTRACT]
    for index in (1, 4):
        instance = order[index]
        folder = base.ROOT / instance
        entry = base.read(folder / "midpoint_next_phases.json")
        expected = entry["actions_freeze_sha256"]
        actions.load(instance, expected)
        if (folder / "mid_actions").exists():
            raise ValueError("Preserve previous midpoint attempts")
        bound.append({"instance_id": instance, "actions_freeze_sha256": expected})
        files.extend((folder / "midpoint_next_phases.json", folder / "mid_actions_freeze.json"))
    ROOT.mkdir(exist_ok=False)
    base.write_json(
        FREEZE,
        {
            "status": "FROZEN_SHARED_MIDPOINT_ACTIONS",
            "tasks": bound,
            "frozen_at_utc": base.now(),
            "source_terminal_protocol": "unchanged",
            "input_sha256": {path.as_posix(): base.digest(path.read_bytes()) for path in files},
        },
    )
    return base.digest(FREEZE.read_bytes())


def execute(expected: str) -> dict:
    if base.digest(FREEZE.read_bytes()) != expected or (ROOT / "acceptance.json").exists():
        raise ValueError("Expected an unused frozen midpoint action tranche")
    plan = base.read(FREEZE)
    if plan["status"] != "FROZEN_SHARED_MIDPOINT_ACTIONS" or any(
        base.digest(Path(path).read_bytes()) != sha for path, sha in plan["input_sha256"].items()
    ):
        raise ValueError("A frozen midpoint tranche input changed")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", base.PORT))
    model = load_yaml("configs/models.yaml")["local_models"][base.MODEL_KEY]
    if model["model_id"] != base.MODEL or model["revision"] != base.REVISION:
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
        with ExitStack() as stack:
            process, pid = terminal.decoder.start_server(
                repository=Path.cwd(),
                distribution=base.DISTRO,
                model_key=base.MODEL_KEY,
                model_snapshot=source,
                served_model_name=base.MODEL,
                port=base.PORT,
                context_tokens=base.CONTEXT,
                stack=stack,
                server_root=server,
            )
            try:
                runtime._wait_for_model(
                    f"http://127.0.0.1:{base.PORT}/v1", base.MODEL, process, 360
                )
                for task in plan["tasks"]:
                    instance, sha = task["instance_id"], task["actions_freeze_sha256"]
                    out = base.ROOT / instance
                    if (out / "mid_actions").exists():
                        raise ValueError("Refusing to overwrite a midpoint attempt")
                    offset = shared.stat().st_size if shared.exists() else 0
                    with (out / "mid_actions_worker.log").open("xb") as log:
                        subprocess.run(
                            [
                                "wsl.exe",
                                "-d",
                                base.DISTRO,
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
                                sha,
                            ],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=1000,
                        )
                    per_task = out / "mid_actions" / "requests.jsonl"
                    per_task.write_bytes(shared.read_bytes()[offset:] if shared.exists() else b"")
                    rows = base.read(out / "mid_actions" / "prepared.json")["branches"]
                    usage = request_log_usage(per_task)
                    if (
                        len(rows) != 2
                        or usage["requests"] != sum(r["model_calls"] for r in rows)
                        or any(
                            usage[f"primary_{dim}_tokens"]
                            != sum(row["usage"][f"{dim}_tokens"] for row in rows)
                            for dim in ("input", "output")
                        )
                    ):
                        raise ValueError("Midpoint action costs and requests do not reconcile")
                    receipt = {
                        "status": "PREPARED_FIXED_RETRY_NATIVE_SUFFIXES",
                        "branches": rows,
                        "server_usage": usage,
                        "manifest_sha256": sha,
                        "completed_at_utc": base.now(),
                        "scored_cells": 0,
                    }
                    base.write_json(out / "mid_actions_acceptance.json", receipt)
                    results.append(
                        {
                            "instance_id": instance,
                            "requests": usage["requests"],
                            "admitted": sum(row["admitted_shell_action"] for row in rows),
                            "receipt_sha256": base.digest(
                                (out / "mid_actions_acceptance.json").read_bytes()
                            ),
                        }
                    )
            finally:
                terminal.decoder.stop_server(process, pid, base.DISTRO, base.MODEL_KEY)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    result = {
        "status": "PREPARED_MIDPOINT_BATCH" if not error else "PAUSED_MIDPOINT_BATCH",
        "manifest_sha256": expected,
        "tasks": results,
        "error": error,
        "completed_at_utc": base.now(),
        "scored_cells": 0,
    }
    if shared.exists():
        result["server_usage"] = request_log_usage(shared)
    base.write_json(ROOT / "acceptance.json", result)
    return result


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
        raise SystemExit(int(result["status"] != "PREPARED_MIDPOINT_BATCH"))
