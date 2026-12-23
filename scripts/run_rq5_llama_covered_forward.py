"""Finish untouched Llama Mini-SWE cells behind an ordered native-response gate."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from scripts import continue_rq5_llama_mini as blocks
from scripts import recover_rq5_llama_native_probes as recovery
from scripts import run_rq5_llama_mini_extension as runner
from scripts import run_rq5_llama_mini_final_block as final_block
from scripts import run_rq5_llama_mini_reviewed_extension as reviewed
from scripts.audit_rq5_llama_transport_smoke import audit_run

ROOT = Path("artifacts/private/rq5_llama_mini/forward_v1")
FREEZE = ROOT / "freeze.json"
AUDITS = Path("artifacts/audits")
SUMMARY = AUDITS / "rq5_llama_mini_forward_v1.json"
SHIM = Path("scripts/run_mini_llama_covered.py")
RUNTIME = runner.runtime


def candidates() -> tuple[list[dict], list[Path]]:
    recovered = runner.load(recovery.AUDIT)
    final_block.validated_manifest()
    reviewed.check_reviewed_subset()
    if (
        recovered["status"] != "PASS_ALL_FOUR_LLAMA_PREFIX_RECOVERIES"
        or recovered["logical_requests_observed"] != 16
        or {row["run_id"] for row in recovered["rows"] if row.get("accepted")}
        != {row["run_id"] for row in runner.load(recovery.DIAGNOSIS)["affected_runs"]}
    ):
        raise ValueError("Every authorized recovery must pass before touching unused cells")
    consumed, attempts = set(), set()
    dependencies = [
        recovery.AUDIT,
        reviewed.CONDITIONS,
        final_block.CONDITIONS,
        reviewed.APPROVAL,
        final_block.APPROVAL,
    ]
    for batch in range(1, 27):
        freeze, audit, _ = blocks.paths(batch)
        manifest, receipt = runner.load(freeze), runner.load(audit)
        ids = {row["instance_id"] for row in manifest["cells"]}
        if (
            receipt["manifest_sha256"] != recovery.sha(freeze)
            or len(ids) != 1
            or ids & consumed
            or (batch < 26 and (receipt["status"] != "PASS" or receipt["accepted"] != 3))
            or len({r["run_id"] for r in receipt["rows"]}) != len(receipt["rows"])
        ):
            raise ValueError("Prior bounded accounting must reconcile")
        consumed |= ids
        attempts.update(row["run_id"] for row in receipt["rows"])
        dependencies.extend([freeze, audit])
    if len(consumed) != 26 or len(attempts) != 77:
        raise ValueError("The recovery must leave exactly 13 untouched cells")
    frozen26 = runner.load(blocks.paths(26)[0])
    [pending] = [cell for cell in frozen26["cells"] if cell["cell_id"] not in attempts]
    plan = [
        {
            "batch": 26,
            "cells": [pending],
            "image_ids": frozen26["image_ids"],
            "condition_manifest": reviewed.CONDITIONS.as_posix(),
        }
    ]
    original = runner.load(runner.CANDIDATE)["cells"]
    valid = {row["instance_id"] for row in runner.load(reviewed.CONDITIONS)["tasks"]}
    remaining = {row["instance_id"] for row in original} - consumed
    frequency = Counter(task.split("__", 1)[0] for task in consumed)
    aliases = subprocess.check_output(
        [
            "wsl.exe",
            "-d",
            runner.DISTRO,
            "--",
            "docker",
            "images",
            "--format",
            "{{.Repository}}:{{.Tag}}",
        ],
        text=True,
        timeout=60,
    ).splitlines()
    for batch in range(27, 31):
        allowed = {final_block.TASK} if batch == 30 else valid
        eligible = sorted(
            remaining & allowed, key=lambda task: (frequency[task.split("__", 1)[0]], task)
        )
        for task in eligible:
            stem, number = task.split("__", 1)[1].rsplit("-", 1)
            agent = [
                name
                for name in aliases
                if name.startswith("ghcr.io/epoch-research/") and f".{task}:" in name
            ]
            harness = [
                name
                for name in aliases
                if name.startswith("swebench/sweb.eval.")
                and name.endswith(f"_{stem}-{number}:latest")
            ]
            if len(agent) != 1 or len(harness) != 1:
                continue
            runner.IMAGES = agent[0], harness[0]
            cells = [row for row in original if row["instance_id"] == task]
            if len(cells) != 3 or any(cell["cell_id"] in attempts for cell in cells):
                raise ValueError("Untouched block changed or includes an original attempt")
            manifest = final_block.CONDITIONS if batch == 30 else reviewed.CONDITIONS
            plan.append(
                {
                    "batch": batch,
                    "cells": cells,
                    "image_ids": runner.image_ids(),
                    "condition_manifest": manifest.as_posix(),
                }
            )
            frequency[task.split("__", 1)[0]] += 1
            remaining.remove(task)
            break
        else:
            raise ValueError(f"No exact cached image pair is available for block {batch}")
    if remaining or sum(len(block["cells"]) for block in plan) != 13:
        raise ValueError("The continuation census does not match the frozen 90 cells")
    return plan, dependencies


def freeze(screen_sha256: str) -> str:
    plan, dependencies = candidates()
    observed = recovery.digest(json.dumps(plan, sort_keys=True).encode())
    if observed != screen_sha256:
        raise ValueError("The continuation differs from the screened unchanged blocks")
    dependencies.extend(
        [
            runner.CANDIDATE,
            runner.HARNESS,
            runner.RAW_CACHE,
            recovery.DATASET,
            SHIM,
            Path(__file__).relative_to(Path.cwd()),
            Path("scripts/run_mini_single.py"),
            Path("src/tracecalib/adapters/rq3_v2_native.py"),
            Path("src/tracecalib/instrumentation/confidence.py"),
            Path("scripts/run_scientific_pilot.py"),
            Path("scripts/serve_local_openai.py"),
            Path("scripts/record_run_evaluation.py"),
            Path("configs/models.yaml"),
            *runner.OFFLINE_ADAPTER.glob("*.py"),
        ]
    )
    ROOT.mkdir(exist_ok=False)
    recovery.write(
        FREEZE,
        {
            "status": "FROZEN_UNTOUCHED_CONTINUATION",
            "blocks": plan,
            "plan_sha256": observed,
            "input_sha256": {p.as_posix(): recovery.sha(p) for p in dependencies},
            "revision": recovery.REVISION,
            "seed": 20260825,
        },
    )
    return recovery.sha(FREEZE)


def cell_run(spec: dict, root: Path, condition: Path, shared: Path, seed: int) -> dict:
    run_id = spec["cell_id"]
    path = root / run_id
    path.mkdir()
    base_url = recovery.BASE_URL
    cell = RUNTIME.PilotCell(
        run_id=run_id,
        instance_id=spec["instance_id"],
        model_key=runner.MODEL_KEY,
        agent_id="mini_swe_agent",
        condition=spec["condition"],
        seed=seed,
    )
    with (path / "orchestration.log").open("xb") as log:
        subprocess.run(
            [
                "wsl.exe",
                "-d",
                runner.DISTRO,
                "--cd",
                RUNTIME._wsl_path(Path.cwd()),
                "--exec",
                "env",
                "PYTHONPATH=src",
                ".venv-agents-wsl/bin/python",
                SHIM.as_posix(),
                cell.instance_id,
                cell.model_key,
                "--run-id",
                run_id,
                "--base-url",
                base_url,
                "--served-model-name",
                recovery.MODEL,
                "--seed",
                str(seed),
                "--condition",
                cell.condition,
                "--condition-manifest",
                RUNTIME._wsl_path(condition),
                "--output-root",
                RUNTIME._wsl_path(root),
                "--request-log",
                RUNTIME._wsl_path(shared),
                "--require-uncertainty",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1500,
        )
    gate = runner.load(path / "native_coverage_gate.json")
    trace = audit_run(path)
    if (
        not trace["passed"]
        or not gate["passed"]
        or gate["verified_native_requests"] != trace["response_event_count"]
        or gate["checkpoints"] != list(recovery.CHECKPOINTS)
    ):
        raise ValueError("A new cell failed the pre-probe native response gate")
    (path / "evaluation").mkdir()
    code, report = RUNTIME._run_evaluation(
        cell,
        repository=Path.cwd(),
        distribution=runner.DISTRO,
        harness_python=Path(".venv-harness-wsl/bin/python"),
        harness_dataset=runner.HARNESS,
        output_root=root,
        model_id=recovery.MODEL,
        timeout_seconds=1800,
        offline_cache=runner.RAW_CACHE,
        offline_adapter=runner.OFFLINE_ADAPTER,
    )
    if code or not report.is_file():
        raise ValueError("The frozen harness did not produce an offline result")
    subprocess.run(
        [
            sys.executable,
            "scripts/record_run_evaluation.py",
            str(report),
            "--run-dir",
            str(path),
            "--harness-cache",
            str(runner.RAW_CACHE),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    evaluation = runner.load(path / "evaluation/summary.json")
    if evaluation["harness_error"] or not (evaluation["completed"] or evaluation["empty_patch"]):
        raise ValueError("The genuine harness did not settle this cell")
    result = {
        "run_id": run_id,
        "condition": cell.condition,
        "accepted": True,
        "resolved": evaluation["resolved"],
        "harness_sha256": evaluation["harness_report_sha256"],
        "preprobe_gate_sha256": recovery.sha(path / "native_coverage_gate.json"),
        "trace": audit_run(path),
    }
    recovery.write(path / "forward_acceptance.json", result)
    return result


def execute(expected: str) -> None:
    manifest = runner.load(FREEZE)
    if recovery.sha(FREEZE) != expected or any(
        recovery.sha(Path(name)) != sha for name, sha in manifest["input_sha256"].items()
    ):
        raise ValueError("The worklist no longer matches its execution freeze")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", runner.PORT))
    if SUMMARY.exists() or (ROOT / "server").exists():
        raise ValueError("Preserve the earlier attempt")
    server = ROOT / "server"
    shared = server / f"{runner.MODEL_KEY}.requests.jsonl"
    rows = []
    status = "PAUSED"
    current = None
    try:
        with ExitStack() as stack:
            process, pid = RUNTIME._start_server(
                repository=Path.cwd(),
                distribution=runner.DISTRO,
                model_key=runner.MODEL_KEY,
                served_model_name=recovery.MODEL,
                model_snapshot=RUNTIME._wsl_path(runner.MODEL_PATH),
                port=runner.PORT,
                context_tokens=32768,
                stack=stack,
                server_root=server,
                record_token_uncertainty=True,
                uncertainty_samples=4,
            )
            try:
                RUNTIME._wait_for_model(recovery.BASE_URL, recovery.MODEL, process, 360)
                if (
                    runner.load(server / f"{runner.MODEL_KEY}.provenance.json")["revision"]
                    != manifest["revision"]
                ):
                    raise ValueError("Unexpected server revision")
                for block in manifest["blocks"]:
                    current = block["batch"]
                    runner.IMAGES = tuple(block["image_ids"])
                    if runner.image_ids() != block["image_ids"]:
                        raise ValueError("The screened cached image identity changed")
                    root = ROOT / f"batch{current:02d}"
                    root.mkdir(exist_ok=False)
                    for cell in block["cells"]:
                        rows.append(
                            cell_run(
                                cell,
                                root,
                                Path(block["condition_manifest"]),
                                shared,
                                manifest["seed"],
                            )
                            | {"batch": current}
                        )
                    recovery.write(
                        root / "acceptance.json",
                        {
                            "status": "PASS",
                            "batch": current,
                            "manifest_sha256": expected,
                            "rows": [row for row in rows if row["batch"] == current],
                        },
                    )
            finally:
                RUNTIME._stop_server(process, pid, runner.DISTRO, runner.MODEL_KEY)
        status = "PASS_ALL_13_UNTOUCHED"
    finally:
        recovery.write(
            SUMMARY,
            {
                "status": status,
                "rows": rows,
                "last_batch_started": current,
                "accepted": len(rows),
                "manifest_sha256": expected,
                "checked_at_utc": recovery.now(),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--freeze", metavar="SCREENED_SHA256")
    mode.add_argument("--execute", metavar="SHA256")
    args = parser.parse_args()
    if args.plan:
        plan, _ = candidates()
        for block in plan:
            print(block["batch"], block["cells"][0]["instance_id"], len(block["cells"]))
        print(recovery.digest(json.dumps(plan, sort_keys=True).encode()))
    elif args.freeze:
        print(freeze(args.freeze), flush=True)
    else:
        execute(args.execute)
        print("PASS_ALL_13_UNTOUCHED", flush=True)
