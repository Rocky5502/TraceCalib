"""Recover the observed missing-editor action and resume only unattempted terminal arms."""

from __future__ import annotations

import argparse
import re
import socket
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import httpx

from scripts import run_rq3_v2_terminal_study as terminal
from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from tracecalib.config import load_yaml
from tracecalib.control.rq3 import Action, ResourceUsage
from tracecalib.instrumentation.uncertainty import request_log_usage

PRESERVED_FAILURE = "stage_blind_conformal-0512"
SHELL_MARKER = re.compile(rb"\nTRACE_CALIB_SHELL_([0-9a-f]{32}):([0-9]+)\n$")
ROOT = terminal.ROOT


def key(cell: dict) -> str:
    return f"{cell['policy_name']}-{cell['budget_completion_tokens']:04d}"


def input_files(root: Path) -> tuple[Path, ...]:
    failed = root / "terminal_arms" / PRESERVED_FAILURE
    return (
        Path(__file__).resolve().relative_to(Path.cwd().resolve()),
        root / "terminal_execution_freeze.json",
        root / "terminal_acceptance.json",
        root / "terminal_worker.log",
        failed / "admission.json",
        failed / "public-action.log",
        failed / "response-1.json",
        root / "candidate.diff",
        *sorted((root / "terminal_arms").glob("*/receipt.json")),
    )


def freeze(instance: str) -> str:
    root = ROOT / instance
    original_hash = terminal.digest((root / "terminal_execution_freeze.json").read_bytes())
    terminal.load(instance, original_hash)
    files = input_files(root)
    failed = root / "terminal_arms" / PRESERVED_FAILURE
    admitted = terminal.read(failed / "admission.json")
    separate = terminal.read(root / "terminal_acceptance.json")
    if (
        separate["status"] != "UNSCORED_TERMINAL_PANEL"
        or separate["server_usage"]["requests"] != 1
        or admitted["command"] != "cd lib/ansible/executor && vi playbook_executor.py"
        or (failed / "public-action.log").read_bytes()
        != b"/bin/bash: line 1: vi: command not found\n"
        or not (root / "candidate.diff").is_file()
        or len(files[8:]) != 10
    ):
        raise ValueError("Recovery is limited to the exact, evidenced missing-editor stop")
    path = root / "terminal_recovery_freeze.json"
    terminal.write_json(
        path,
        {
            "status": "FROZEN_SHELL_EXIT_ATTRIBUTION_RECOVERY",
            "original_manifest_sha256": original_hash,
            "preserved_policy_arm": PRESERVED_FAILURE,
            "decisions": (
                "Preserve the first request and observed missing-editor failure. "
                "The command changes only the shell directory before attempting the absent editor. "
                "Reuse the baseline patch and grade. The interrupted command's elapsed wall time "
                "is unavailable. Exclude this arm from comparisons requiring complete costs."
            ),
            "input_sha256": {p.as_posix(): terminal.digest(p.read_bytes()) for p in files},
        },
    )
    return terminal.digest(path.read_bytes())


def load(instance: str, expected: str) -> tuple[dict, dict]:
    root = ROOT / instance
    path = root / "terminal_recovery_freeze.json"
    if terminal.digest(path.read_bytes()) != expected:
        raise ValueError("Expected the exact frozen recovery inputs")
    recovery = terminal.read(path)
    if any(terminal.digest(Path(p).read_bytes()) != h for p, h in recovery["input_sha256"].items()):
        raise ValueError("An original terminal-side receipt changed")
    return recovery, terminal.load(instance, recovery["original_manifest_sha256"])


def dispatch(cid: str, cwd: str, command: str, output: Path, cap: int) -> tuple[int, float]:
    mark = uuid4().hex
    shell = 'bash -c "$1"; code=$?; printf "\\nTRACE_CALIB_SHELL_%s:%s\\n" "$2" "$code" >&2'
    start = time.monotonic()
    result = subprocess.run(
        ["docker", "exec", "-w", cwd, cid, "bash", "-c", shell, "tracecalib", command, mark],
        capture_output=True,
        timeout=cap,
    )
    elapsed = time.monotonic() - start
    (output / "public-action.log").write_bytes(result.stdout + result.stderr)
    match = SHELL_MARKER.search(result.stderr)
    if result.returncode or match is None or match[1].decode() != mark or elapsed > cap:
        raise RuntimeError("Docker dispatch has no settled in-container shell receipt")
    exit_code = int(match[2])
    terminal.write_json(
        output / "dispatch.json", {"shell_exit": exit_code, "wall_seconds": elapsed}
    )
    return exit_code, elapsed


def run_new(client, manifest, state, cell, output, baseline):
    action, budget = Action(cell["action"]), cell["budget_completion_tokens"]
    if action in {Action.ABSTAIN, Action.CONTINUE, Action.REEXECUTE} or budget == 0:
        return terminal.run_arm(client, manifest, state, cell, output, baseline)
    chat = [
        *state["messages"][:-1],
        {
            "role": "user",
            "content": (
                cell["directive"]["instruction"] + "\nWork inside the current offline checkout. "
                "Return one JSON object with the command field and no other fields."
            ),
        },
    ]
    with ExitStack() as stack:
        cid = terminal.start_isolated(stack, state["image_id"])
        if terminal.docker("inspect", "--format", "{{.Image}}", cid) != state["image_id"]:
            raise ValueError("Branch did not restore the frozen terminal filesystem")
        cwd = state["cwd"]
        original = terminal.workspace_diff(cid, cwd)
        admission = terminal.request_action(client, chat, manifest, budget, output)
        terminal.write_json(output / "admission.json", asdict(admission))
        if admission.status in {"UNSETTLED_USAGE", "RESERVATION_EXCEEDED", "INFRASTRUCTURE_STOP"}:
            raise RuntimeError(f"Structured request requires reconciliation: {admission.status}")
        if admission.command is None:
            return baseline, admission.usage, admission.status, len(admission.attempts)
        exit_code, wall = dispatch(cid, cwd, admission.command, output, manifest["action_seconds"])
        if admission.usage.wall_seconds + wall > 260:
            raise ValueError("Terminal action crossed its branch wall budget")
        patch = terminal.workspace_diff(cid, cwd)
        usage = replace(
            admission.usage,
            wall_seconds=admission.usage.wall_seconds + wall,
            tests=int(bool(terminal.PUBLIC_TEST.search(admission.command))),
        )
        return (
            (patch if patch != original else baseline),
            usage,
            ("EXECUTED" if exit_code == 0 else "VALID_AGENT_COMMAND_FAILURE"),
            len(admission.attempts),
        )


def worker(instance: str, expected: str) -> None:
    from scripts.grade_rq3_v2_candidate import grade_candidate

    recovery, manifest = load(instance, expected)
    root = ROOT / instance
    state = terminal.read(root / "terminal_checkpoint.json")
    [task] = [
        row for row in terminal.read(terminal.COHORT)["tasks"] if row["instance_id"] == instance
    ]
    task = task | {"image": f"{terminal.REPOSITORY}@{task['image_digest']}"}
    assets = Path("artifacts/private/rq3_v2/cohort_verifiers") / instance
    hashes = {
        k: r["sha256"] for k, r in terminal.read(terminal.VERIFIERS)["entries"][instance].items()
    }
    accepted = terminal.read(root / "offline_grade.json")
    scores = {accepted["candidate_sha256"]: accepted}
    baseline = (root / "candidate.diff").read_bytes()
    if terminal.digest(baseline) not in scores:
        raise ValueError("Baseline patch and recorded verifier score disagree")
    prior = root / "terminal_arms"
    resumed = root / "terminal_recovered_arms"
    resumed.mkdir(exist_ok=False)
    rows = []
    with httpx.Client(timeout=120, trust_env=False) as client:
        for cell in manifest["cells"]:
            label = key(cell)
            existing = prior / label / "receipt.json"
            if existing.exists():
                rows.append(terminal.read(existing))
                continue
            output = resumed / label
            output.mkdir()
            lost_wall = label == recovery["preserved_policy_arm"]
            if lost_wall:
                logged = terminal.read(prior / label / "admission.json")["usage"]
                patch, usage, result, calls = (
                    baseline,
                    ResourceUsage(**logged),
                    "VALID_AGENT_COMMAND_FAILURE",
                    1,
                )
            else:
                patch, usage, result, calls = run_new(
                    client, manifest, state, cell, output, baseline
                )
            sha = terminal.digest(patch)
            candidate = output / "candidate.diff"
            candidate.write_bytes(patch)
            reused = sha in scores
            if not reused:
                scores[sha] = grade_candidate(
                    task, assets, hashes, candidate, sha, output / "grade"
                )
            accounted = asdict(usage)
            if lost_wall:
                accounted["wall_seconds"] = None
            row = {
                "policy_name": cell["policy_name"],
                "budget": cell["budget_completion_tokens"],
                "action": cell["action"],
                "post_gate": result,
                "usage": accounted,
                "model_requests": calls,
                "checkpoint_sha256": cell["checkpoint_sha256"],
                "patch_sha256": sha,
                "grade_reused": reused,
                "resolved": scores[sha]["resolved"],
                "cost_complete": not lost_wall,
                "command_wall_time_available": not lost_wall,
            }
            terminal.write_json(output / "receipt.json", row)
            rows.append(row)
    terminal.write_json(resumed / "completed_panel.json", {"rows": rows})


def execute(instance: str, expected: str) -> dict:
    load(instance, expected)
    root = ROOT / instance
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", terminal.PORT))
    server = root / "terminal_recovery_server"
    log = server / f"{terminal.MODEL_KEY}.requests.jsonl"
    summary = {"status": "UNSCORED_TERMINAL_RECOVERY"}
    try:
        model = load_yaml("configs/models.yaml")["local_models"][terminal.MODEL_KEY]
        if model["revision"] != terminal.REVISION or model["model_id"] != terminal.MODEL:
            raise ValueError("Unexpected model identity")
        snapshot = resolve_model_source(
            terminal.MODEL_KEY,
            model,
            terminal.read(Path("artifacts/local_models.json")),
            terminal.read(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = terminal.decoder.start_server(
                repository=Path.cwd(),
                distribution=terminal.DISTRO,
                model_key=terminal.MODEL_KEY,
                model_snapshot=snapshot,
                served_model_name=terminal.MODEL,
                port=terminal.PORT,
                context_tokens=terminal.CONTEXT,
                stack=stack,
                server_root=server,
            )
            try:
                runtime._wait_for_model(
                    f"http://127.0.0.1:{terminal.PORT}/v1",
                    terminal.MODEL,
                    process,
                    360,
                )
                with (root / "terminal_recovery_worker.log").open("xb") as out:
                    subprocess.run(
                        [
                            "wsl.exe",
                            "-d",
                            terminal.DISTRO,
                            "--cd",
                            runtime._wsl_path(Path.cwd()),
                            "env",
                            "PYTHONPATH=.:src:scripts",
                            ".venv-agents-wsl/bin/python",
                            "-m",
                            "scripts.recover_rq3_v2_terminal_study",
                            "--worker",
                            instance,
                            "--expected",
                            expected,
                        ],
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=1800,
                    )
            finally:
                terminal.decoder.stop_server(process, pid, terminal.DISTRO, terminal.MODEL_KEY)
        panel = terminal.read(root / "terminal_recovered_arms" / "completed_panel.json")["rows"]
        first = terminal.read(root / "terminal_acceptance.json")["server_usage"]
        live = request_log_usage(log)
        if (
            len(panel) != 21
            or sum(r["model_requests"] for r in panel) != first["requests"] + live["requests"]
        ):
            raise ValueError("Recovered panel and combined request count differ")
        for name in ("input", "output"):
            field = f"primary_{name}_tokens"
            if sum(r["usage"][f"{name}_tokens"] for r in panel) != first[field] + live[field]:
                raise ValueError("Recovered panel and combined usage differ")
        summary.update(
            status="SCORED_TERMINAL_PANEL",
            scored_terminal_cells=21,
            resolved=sum(r["resolved"] for r in panel),
            complete_cost_cells=sum(r.get("cost_complete", True) for r in panel),
        )
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError) as error:
        summary["error"] = f"{type(error).__name__}: {error}"
    if log.is_file():
        summary["fresh_server_usage"] = request_log_usage(log)
    terminal.write_json(
        root / "terminal_recovery_acceptance.json",
        summary
        | {
            "instance_id": instance,
            "manifest_sha256": expected,
            "completed_at_utc": terminal.now(),
        },
    )
    return summary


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
        raise SystemExit(int(result["status"] != "SCORED_TERMINAL_PANEL"))
