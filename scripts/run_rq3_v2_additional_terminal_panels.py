"""Queue accepted native checkpoints on the audited terminal worker."""

from __future__ import annotations

import argparse
import socket
import subprocess
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from scripts import continue_rq3_v2_terminal_panels as runner
from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_terminal_study as terminal
from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage

ROOT = Path("artifacts/private/rq3_v2")
SCRIPT = Path("scripts/run_rq3_v2_additional_terminal_panels.py")


def bound_batch(name: str) -> Path:
    if not name.isascii() or not name.isdecimal() or len(name) != 2 or int(name) < 3:
        raise ValueError("Expected a two-digit batch identifier starting at 03")
    return ROOT / f"accepted_terminal_batch_{name}"


def freeze(name: str, instances: list[str]) -> str:
    out = bound_batch(name)
    order = base.read(base.FROZEN)["task_order"]
    if (
        not 1 <= len(instances) <= 4
        or len(set(instances)) != len(instances)
        or instances != [instance for instance in order if instance in instances]
    ):
        raise ValueError("Use one to four distinct admitted tasks in frozen order")
    deps = [
        SCRIPT,
        base.COHORT,
        base.FROZEN,
        base.VERIFIERS,
        terminal.decoder.CONTRACT,
        Path("scripts/continue_rq3_v2_terminal_panels.py"),
        Path("scripts/run_rq3_v2_terminal_study.py"),
        Path("scripts/recover_rq3_v2_terminal_study.py"),
        Path("scripts/serve_local_openai.py"),
        Path("scripts/serve_rq3_single_action.py"),
        Path("scripts/grade_rq3_v2_candidate.py"),
    ]
    panels = {}
    for instance in instances:
        folder = base.ROOT / instance
        if (
            (folder / "terminal_arms").exists()
            or (ROOT / "terminal_batch_v2" / instance).exists()
            or any(ROOT.glob(f"accepted_terminal_batch_*/{instance}"))
        ):
            raise ValueError("Existing terminal attempts stay immutable")
        record, grade, accepted = runner.accepted_baseline(instance)
        plan = folder / "policy_decisions.json"
        checkpoint = folder / "terminal_checkpoint.json"
        decisions = base.read(plan)
        sha = base.digest(checkpoint.read_bytes())
        cells = [c for c in decisions["cells"] if c["checkpoint"] == 1.0]
        if (
            decisions["terminal_features_sha256"] != accepted["features_sha256"]
            or len(cells) != 21
            or len({(r["policy_name"], r["budget_completion_tokens"]) for r in cells}) != 21
            or any(cell["checkpoint_sha256"] != sha for cell in cells)
        ):
            raise ValueError("The frozen terminal cells differ from their accepted checkpoint")
        if any(
            c["action"] == "reexecute"
            and c["admission_disposition"] != "NO_OBSERVED_PUBLIC_TEST_TO_REPEAT"
            for c in cells
        ):
            raise ValueError("Observed public-test re-execution needs a bound command receipt")
        panels[instance] = {
            "cells": cells,
            "grade": grade.as_posix(),
            "baseline": record.as_posix(),
        }
        deps.extend((record, grade, plan, checkpoint, folder / "candidate.diff"))
    out.mkdir(parents=True, exist_ok=False)
    path = out / "freeze.json"
    base.write_json(
        path,
        {
            "status": "FROZEN_ACCEPTED_TERMINAL_BATCH_V2",
            "frozen_at_utc": base.now(),
            "seed": base.read(base.FROZEN)["seed"],
            "request_reservation": asdict(terminal.REQUEST),
            "action_seconds": terminal.ACTION_SECONDS,
            "panels": panels,
            "input_sha256": {p.as_posix(): base.digest(p.read_bytes()) for p in deps},
        },
    )
    return base.digest(path.read_bytes())


def bind_runner(name: str) -> Path:
    # The audited worker binds all receipts under these two workspace paths.
    root = bound_batch(name)
    runner.ROOT, runner.FREEZE = root, root / "freeze.json"
    return root


def execute(name: str, expected: str) -> dict:
    root = bind_runner(name)
    manifest = runner.load(expected)
    if (root / "acceptance.json").exists() or any((root / i).exists() for i in manifest["panels"]):
        raise ValueError("Reconcile a previous attempt before any continuation")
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
    server = root / "server"
    shared = server / f"{base.MODEL_KEY}.requests.jsonl"
    panels = []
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
                for instance in manifest["panels"]:
                    offset = shared.stat().st_size if shared.exists() else 0
                    with (root / f"{instance}.worker.log").open("xb") as log:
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
                                "scripts.run_rq3_v2_additional_terminal_panels",
                                "--worker",
                                instance,
                                "--batch",
                                name,
                                "--expected",
                                expected,
                            ],
                            check=True,
                            timeout=2400,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    out = root / instance
                    per_task = out / "requests.jsonl"
                    per_task.write_bytes(shared.read_bytes()[offset:] if shared.exists() else b"")
                    usage = request_log_usage(per_task)
                    rows = base.read(out / "cells.json")["rows"]
                    if (
                        len(rows) != 21
                        or usage["requests"] != sum(r["model_requests"] for r in rows)
                        or any(
                            usage[f"primary_{k}_tokens"]
                            != sum(r["usage"][f"{k}_tokens"] for r in rows)
                            for k in ("input", "output")
                        )
                    ):
                        raise ValueError("Per-task terminal usage does not reconcile")
                    receipt = {
                        "status": "SCORED_TERMINAL_PANEL",
                        "instance_id": instance,
                        "scored_cells": 21,
                        "resolved": sum(r["resolved"] for r in rows),
                        "strict_census_cells": sum(r["strict_census_eligible"] for r in rows),
                        "usage": usage,
                        "cells_sha256": base.digest((out / "cells.json").read_bytes()),
                    }
                    base.write_json(out / "acceptance.json", receipt)
                    panels.append(receipt)
            finally:
                terminal.decoder.stop_server(process, pid, base.DISTRO, base.MODEL_KEY)
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    result = {
        "status": "SCORED_BATCH" if not error else "PARTIAL_TERMINAL_BATCH",
        "manifest_sha256": expected,
        "panels": panels,
        "error": error,
        "completed_at_utc": base.now(),
    }
    if shared.exists():
        result["total_usage_including_partial_attempts"] = request_log_usage(shared)
    base.write_json(root / "acceptance.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze", nargs="+")
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--worker")
    cli.add_argument("--batch", required=True)
    cli.add_argument("--expected")
    args = cli.parse_args()
    if args.freeze:
        print(freeze(args.batch, args.freeze))
    elif args.worker:
        bind_runner(args.batch)
        runner.worker(args.worker, args.expected)
    else:
        result = execute(args.batch, args.expected)
        print(result["status"])
        raise SystemExit(int(result["status"] != "SCORED_BATCH"))
