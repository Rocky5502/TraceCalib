"""Score the next accepted terminal panels on one pinned structured server."""

from __future__ import annotations

import argparse
import socket
import subprocess
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import httpx

from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_terminal_study as terminal
from scripts import run_scientific_pilot as runtime
from scripts.reconcile_rq3_v2_collection_failure import RECEIPT as RECONCILED
from scripts.recover_rq3_v2_terminal_study import run_new
from scripts.run_full_study import resolve_model_source
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage

ROOT = Path("artifacts/private/rq3_v2/terminal_batch_v2")
SCRIPT = Path("scripts/continue_rq3_v2_terminal_panels.py")
FREEZE = ROOT / "freeze.json"


def accepted_baseline(instance: str) -> tuple[Path, Path, dict]:
    task = base.ROOT / instance
    record = task / "acceptance.json"
    original = base.read(record)
    if original["status"] == "SCORED_FROZEN_BASELINE":
        return record, task / "offline_grade.json", original
    reconciled = base.read(RECONCILED)
    if (
        reconciled["instance_id"] != instance
        or reconciled["status"] != "SCORED_FROZEN_BASELINE"
        or reconciled["before_sha256"] != base.digest(record.read_bytes())
        or reconciled["resolved"]
        or reconciled["reward"] != 0
        or reconciled["strict_census_eligible"]
    ):
        raise ValueError("Baseline is neither accepted nor explicitly reconciled")
    return RECONCILED, RECONCILED, reconciled


def freeze() -> str:
    order = base.read(base.FROZEN)["task_order"]
    first = base.ROOT / order[0] / "terminal_recovery_acceptance.json"
    if base.read(first)["status"] != "SCORED_TERMINAL_PANEL":
        raise ValueError("The terminal recovery gate must pass first")
    # The second and third tasks already have independently accepted baselines.
    sources = [
        SCRIPT,
        base.COHORT,
        base.FROZEN,
        base.VERIFIERS,
        first,
        terminal.decoder.CONTRACT,
        Path("scripts/run_rq3_v2_terminal_study.py"),
        Path("scripts/recover_rq3_v2_terminal_study.py"),
        Path("scripts/grade_rq3_v2_candidate.py"),
        Path("scripts/serve_rq3_single_action.py"),
        Path("scripts/serve_local_openai.py"),
    ]
    panels = {}
    for instance in order[1:3]:
        task = base.ROOT / instance
        record, grade, baseline = accepted_baseline(instance)
        plan = task / "policy_decisions.json"
        decisions = base.read(plan)
        checkpoint = task / "terminal_checkpoint.json"
        checkpoint_sha = base.digest(checkpoint.read_bytes())
        cells = [cell for cell in decisions["cells"] if cell["checkpoint"] == 1.0]
        if (
            decisions["terminal_features_sha256"] != baseline["features_sha256"]
            or len(cells) != 21
            or len({(r["policy_name"], r["budget_completion_tokens"]) for r in cells}) != 21
            or any(cell["checkpoint_sha256"] != checkpoint_sha for cell in cells)
        ):
            raise ValueError("Terminal batch inputs do not describe the accepted native checkpoint")
        if any(
            cell["action"] == "reexecute"
            and cell["admission_disposition"] != "NO_OBSERVED_PUBLIC_TEST_TO_REPEAT"
            for cell in cells
        ):
            raise ValueError(
                "This batch cannot execute an observed-test retry without a bound receipt"
            )
        panels[instance] = {
            "cells": cells,
            "grade": grade.as_posix(),
            "baseline": record.as_posix(),
        }
        sources.extend((record, grade, checkpoint, plan, task / "candidate.diff"))
    ROOT.mkdir(parents=True, exist_ok=False)
    base.write_json(
        FREEZE,
        {
            "status": "FROZEN_ACCEPTED_TERMINAL_BATCH_V2",
            "frozen_at_utc": base.now(),
            "seed": base.read(base.FROZEN)["seed"],
            "request_reservation": asdict(terminal.REQUEST),
            "action_seconds": terminal.ACTION_SECONDS,
            "panels": panels,
            "input_sha256": {p.as_posix(): base.digest(p.read_bytes()) for p in sources},
        },
    )
    return base.digest(FREEZE.read_bytes())


def load(expected: str) -> dict:
    if base.digest(FREEZE.read_bytes()) != expected:
        raise ValueError("Expected the hash of the frozen terminal batch")
    manifest = base.read(FREEZE)
    if manifest["status"] != "FROZEN_ACCEPTED_TERMINAL_BATCH_V2" or any(
        base.digest(Path(p).read_bytes()) != sha for p, sha in manifest["input_sha256"].items()
    ):
        raise ValueError("A frozen terminal batch input changed")
    return manifest


def worker(instance: str, expected: str) -> None:
    from scripts.grade_rq3_v2_candidate import grade_candidate

    manifest = load(expected)
    panel = manifest["panels"][instance]
    native = base.ROOT / instance
    checkpoint = base.read(native / "terminal_checkpoint.json")
    [task] = [item for item in base.read(base.COHORT)["tasks"] if item["instance_id"] == instance]
    task = task | {"image": f"{base.REPOSITORY}@{task['image_digest']}"}
    assets = Path("artifacts/private/rq3_v2/cohort_verifiers") / instance
    hashes = {k: v["sha256"] for k, v in base.read(base.VERIFIERS)["entries"][instance].items()}
    grade = base.read(Path(panel["grade"]))
    scores = {grade["candidate_sha256"]: grade}
    candidate = (native / "candidate.diff").read_bytes()
    if base.digest(candidate) not in scores:
        raise ValueError("Baseline patch and verifier receipt differ")
    out = ROOT / instance
    out.mkdir(exist_ok=False)
    rows = []
    with httpx.Client(timeout=120, trust_env=False) as session:
        for cell in panel["cells"]:
            label = f"{cell['policy_name']}-{cell['budget_completion_tokens']:04d}"
            item = out / label
            item.mkdir()
            patch, usage, state, calls = run_new(
                session, manifest, checkpoint, cell, item, candidate
            )
            sha = base.digest(patch)
            reuse = sha in scores
            path = item / "candidate.diff"
            path.write_bytes(patch)
            if not reuse:
                scores[sha] = grade_candidate(task, assets, hashes, path, sha, item / "grade")
            evaluated = scores[sha]
            row = {
                "policy_name": cell["policy_name"],
                "budget": cell["budget_completion_tokens"],
                "action": cell["action"],
                "disposition": state,
                "resolved": evaluated["resolved"],
                "strict_census_eligible": evaluated.get("strict_census_eligible", True),
                "checkpoint_sha256": cell["checkpoint_sha256"],
                "usage": asdict(usage),
                "model_requests": calls,
                "patch_sha256": sha,
                "grade_reused": reuse,
            }
            base.write_json(item / "receipt.json", row)
            rows.append(row)
    base.write_json(out / "cells.json", {"rows": rows})


def execute(expected: str) -> dict:
    manifest = load(expected)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", base.PORT))
    if any((ROOT / instance).exists() for instance in manifest["panels"]):
        raise ValueError("Preserve any existing arm receipts. Reconcile incomplete attempts first.")
    server = ROOT / "server"
    shared = server / f"{base.MODEL_KEY}.requests.jsonl"
    panels = []
    error = None
    try:
        model = load_yaml("configs/models.yaml")["local_models"][base.MODEL_KEY]
        if model["model_id"] != base.MODEL or model["revision"] != base.REVISION:
            raise ValueError("Unexpected Mistral identity")
        source = resolve_model_source(
            base.MODEL_KEY,
            model,
            base.read(Path("artifacts/local_models.json")),
            base.read(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = terminal.decoder.start_server(
                repository=Path.cwd(),
                distribution=base.DISTRO,
                model_key=base.MODEL_KEY,
                served_model_name=base.MODEL,
                model_snapshot=source,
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
                    with (ROOT / f"{instance}.worker.log").open("xb") as log:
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
                                "scripts.continue_rq3_v2_terminal_panels",
                                "--worker",
                                instance,
                                "--expected",
                                expected,
                            ],
                            check=True,
                            timeout=2400,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    out = ROOT / instance
                    requests = out / "requests.jsonl"
                    requests.write_bytes(shared.read_bytes()[offset:] if shared.exists() else b"")
                    usage = request_log_usage(requests)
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
                        raise ValueError(
                            "Terminal panel usage did not reconcile to the native server"
                        )
                    receipt = {
                        "instance_id": instance,
                        "status": "SCORED_TERMINAL_PANEL",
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
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    result = {
        "status": "SCORED_BATCH" if not error else "PARTIAL_TERMINAL_BATCH",
        "manifest_sha256": expected,
        "completed_at_utc": base.now(),
        "error": error,
        "panels": panels,
    }
    if shared.is_file():
        result["total_usage_including_partial_attempts"] = request_log_usage(shared)
    base.write_json(ROOT / "acceptance.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    mode.add_argument("--worker", metavar="INSTANCE")
    cli.add_argument("--expected")
    args = cli.parse_args()
    if args.freeze:
        print(freeze())
    elif args.worker:
        worker(args.worker, args.expected)
    else:
        result = execute(args.execute)
        print(result["status"])
        raise SystemExit(int(result["status"] != "SCORED_BATCH"))
