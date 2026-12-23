"""Execute the terminal RQ3 study arms for a captured cohort task."""

from __future__ import annotations

import argparse
import socket
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from scripts import run_rq3_pro_v2_structured_pair as decoder
from scripts import run_scientific_pilot as runtime
from scripts.preflight_rq3_pro_v2_checkpoint import docker, start_isolated
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_action_admission_gate import canonical
from scripts.run_rq3_v2_cohort_baseline import (
    COHORT,
    CONTEXT,
    DISTRO,
    FROZEN,
    MODEL,
    MODEL_KEY,
    PORT,
    PUBLIC_TEST,
    REPOSITORY,
    REVISION,
    ROOT,
    VERIFIERS,
    digest,
    now,
    read,
    write_json,
)
from tracecalib.config import load_yaml
from tracecalib.control.rq3 import Action, ResourceUsage
from tracecalib.control.rq3_action_recovery import ActionReply, admit_action
from tracecalib.control.rq3_single_action import recovery_wire_text
from tracecalib.instrumentation.uncertainty import request_log_usage
from tracecalib.providers.chat_messages import mistral_alternating_messages

SOURCE = Path("scripts/run_rq3_v2_terminal_study.py")
REQUEST = ResourceUsage(input_tokens=CONTEXT, output_tokens=512, wall_seconds=125)
ACTION_SECONDS = 10


def freeze(instance: str) -> str:
    root = ROOT / instance
    accepted = read(root / "acceptance.json")
    accepted_cells = read(root / "policy_decisions.json")
    if (
        accepted["status"] != "SCORED_FROZEN_BASELINE"
        or accepted["freeze_sha256"] != digest(FROZEN.read_bytes())
        or accepted_cells["terminal_features_sha256"] != accepted["features_sha256"]
    ):
        raise ValueError("Missing accepted baseline or immutable decisions")
    cells = [cell for cell in accepted_cells["cells"] if cell["checkpoint"] == 1.0]
    if (
        len(cells) != 21
        or len({(row["policy_name"], row["budget_completion_tokens"]) for row in cells}) != 21
    ):
        raise ValueError("Incomplete frozen terminal policy and budget census")
    checkpoint = root / "terminal_checkpoint.json"
    checkpoint_sha = digest(checkpoint.read_bytes())
    if any(row["checkpoint_sha256"] != checkpoint_sha for row in cells):
        raise ValueError("Terminal arms do not share one native checkpoint")
    rated = root / "offline_grade.json"
    write_json(
        root / "terminal_execution_freeze.json",
        {
            "status": "FROZEN_TERMINAL_PANEL_ONLY",
            "frozen_at_utc": now(),
            "checkpoint_sha256": checkpoint_sha,
            "task_id": instance,
            "candidate_reuse": "Reuse a grade only within the same task and candidate SHA-256.",
            "zero_added_budget": "Do not dispatch commands. Apply any abstention decision.",
            "action_seconds": ACTION_SECONDS,
            "request_reservation": asdict(REQUEST),
            "seed": read(FROZEN)["seed"],
            "cells": cells,
            "input_sha256": {
                path.as_posix(): digest(path.read_bytes())
                for path in (
                    SOURCE,
                    FROZEN,
                    checkpoint,
                    root / "terminal_features.json",
                    root / "policy_decisions.json",
                    root / "acceptance.json",
                    rated,
                    COHORT,
                    VERIFIERS,
                    decoder.CONTRACT,
                    Path("scripts/serve_rq3_single_action.py"),
                    Path("scripts/serve_local_openai.py"),
                    Path("scripts/grade_rq3_v2_candidate.py"),
                    Path("src/tracecalib/control/rq3_action_recovery.py"),
                    Path("src/tracecalib/control/rq3_single_action.py"),
                )
            },
        },
    )
    return digest((root / "terminal_execution_freeze.json").read_bytes())


def load(instance: str, expected: str) -> dict:
    path = ROOT / instance / "terminal_execution_freeze.json"
    if digest(path.read_bytes()) != expected:
        raise ValueError("Unexpected terminal execution freeze")
    manifest = read(path)
    if (
        manifest["status"] != "FROZEN_TERMINAL_PANEL_ONLY"
        or manifest["task_id"] != instance
        or any(digest(Path(p).read_bytes()) != h for p, h in manifest["input_sha256"].items())
    ):
        raise ValueError("Frozen terminal inputs changed")
    return manifest


def request_action(client, base, manifest, limit, output):
    calls = 0

    def query(notice: str | None, cap: int) -> ActionReply:
        nonlocal calls
        calls += 1
        chat = base if notice is None else [*base, {"role": "user", "content": decoder.RETRY}]
        payload = {
            "model": MODEL,
            "messages": mistral_alternating_messages(chat)[0],
            "max_tokens": cap,
            "seed": manifest["seed"],
            "temperature": 0.0,
            "n": 1,
        }
        write_json(
            output / f"request-{calls}.json",
            {
                "state": "reserved",
                "sha256": digest(canonical(payload)),
                "format_retry": bool(notice),
            },
        )
        start = time.monotonic()
        try:
            response = client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            [choice] = data["choices"]
            tokens = (data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"])
            text, stop = choice["message"]["content"], choice["finish_reason"]
            if (
                data["model"] != MODEL
                or not isinstance(text, str)
                or any(type(value) is not int or value < 0 for value in tokens)
            ):
                raise ValueError("Unexpected model identity or token receipt")
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            write_json(output / f"unsettled-{calls}.json", {"error_type": type(exc).__name__})
            return ActionReply("", None, None, False)
        usage = ResourceUsage(
            input_tokens=tokens[0], output_tokens=tokens[1], wall_seconds=time.monotonic() - start
        )
        write_json(output / f"response-{calls}.json", {"usage": asdict(usage), "payload": data})
        return ActionReply(recovery_wire_text(text, stop), stop, usage)

    budget = ResourceUsage(input_tokens=2 * CONTEXT, output_tokens=limit, wall_seconds=260, tests=1)
    return admit_action(budget, lambda _: ResourceUsage(**manifest["request_reservation"]), query)


def workspace_diff(cid: str, cwd: str) -> bytes:
    return subprocess.run(
        [
            "docker",
            "exec",
            "-w",
            cwd,
            cid,
            "git",
            "-c",
            "core.fileMode=false",
            "diff",
            "--binary",
            "HEAD",
            "--",
            ".",
            ":(exclude)patch.txt",
        ],
        capture_output=True,
        check=True,
        timeout=45,
    ).stdout


def run_arm(client, manifest, state, cell, output, baseline):
    action = Action(cell["action"])
    budget = cell["budget_completion_tokens"]
    if action is Action.ABSTAIN:
        return b"", ResourceUsage(), "ABSTAINED", 0
    if action is Action.CONTINUE or budget == 0:
        return baseline, ResourceUsage(), "UNCHANGED", 0
    if action is Action.REEXECUTE:
        if cell["admission_disposition"] == "NO_OBSERVED_PUBLIC_TEST_TO_REPEAT":
            return baseline, ResourceUsage(), "NO_OBSERVED_PUBLIC_TEST", 0
        # The current task has no recorded test. Future REEXECUTE cases need the
        # explicit action receipt rather than a generated or guessed test.
        raise ValueError("Public-test replay requires a bound command receipt")
    messages = state["messages"]
    if not messages or messages[-1]["role"] != "exit":
        raise ValueError("Expected a native terminal checkpoint")
    instruction = cell["directive"]["instruction"]
    chat = [
        *messages[:-1],
        {
            "role": "user",
            "content": (
                instruction + "\nWork inside the current offline checkout. "
                "Return one JSON object with the command field and no other fields."
            ),
        },
    ]
    with ExitStack() as stack:
        cid = start_isolated(stack, state["image_id"])
        if docker("inspect", "--format", "{{.Image}}", cid) != state["image_id"]:
            raise ValueError("Restored branch differs from its frozen filesystem image")
        cwd = state["cwd"]
        original = workspace_diff(cid, cwd)
        admission = request_action(client, chat, manifest, budget, output)
        write_json(output / "admission.json", asdict(admission))
        if admission.status in {"UNSETTLED_USAGE", "RESERVATION_EXCEEDED", "INFRASTRUCTURE_STOP"}:
            raise RuntimeError(f"Fail-closed terminal request {admission.status}")
        if admission.command is None:
            return baseline, admission.usage, admission.status, len(admission.attempts)
        start = time.monotonic()
        cmd = ["docker", "exec", "-w", cwd, cid, "/bin/bash", "-c", admission.command]
        result = subprocess.run(cmd, capture_output=True, timeout=manifest["action_seconds"])
        elapsed = time.monotonic() - start
        (output / "public-action.log").write_bytes(result.stdout + result.stderr)
        if elapsed > manifest["action_seconds"] or admission.usage.wall_seconds + elapsed > 260:
            raise ValueError("Terminal dispatch exceeded its frozen wall budget")
        if result.returncode in {125, 126, 127}:
            raise RuntimeError("Terminal dispatch requires exit-code attribution before scoring")
        patch = workspace_diff(cid, cwd)
        usage = replace(
            admission.usage,
            wall_seconds=admission.usage.wall_seconds + elapsed,
            tests=int(bool(PUBLIC_TEST.search(admission.command))),
        )
        return (
            (patch if patch != original else baseline),
            usage,
            "EXECUTED",
            len(admission.attempts),
        )


def worker(instance: str, expected: str) -> None:
    from scripts.grade_rq3_v2_candidate import grade_candidate

    root = ROOT / instance
    manifest = load(instance, expected)
    state = read(root / "terminal_checkpoint.json")
    [task] = [row for row in read(COHORT)["tasks"] if row["instance_id"] == instance]
    task = task | {"image": f"{REPOSITORY}@{task['image_digest']}"}
    assets = Path("artifacts/private/rq3_v2/cohort_verifiers") / instance
    hashes = {key: row["sha256"] for key, row in read(VERIFIERS)["entries"][instance].items()}
    scores = {
        read(root / "offline_grade.json")["candidate_sha256"]: read(root / "offline_grade.json")
    }
    baseline = (root / "candidate.diff").read_bytes()
    if digest(baseline) not in scores:
        raise ValueError("Accepted baseline candidate changed")
    stage = root / "terminal_arms"
    stage.mkdir(exist_ok=False)
    rows = []
    with httpx.Client(timeout=120, trust_env=False) as client:
        for cell in manifest["cells"]:
            key = f"{cell['policy_name']}-{cell['budget_completion_tokens']:04d}"
            output = stage / key
            output.mkdir()
            patch, usage, disposition, calls = run_arm(
                client, manifest, state, cell, output, baseline
            )
            sha = digest(patch)
            candidate = output / "candidate.diff"
            candidate.write_bytes(patch)
            reused = sha in scores
            if not reused:
                scores[sha] = grade_candidate(
                    task, assets, hashes, candidate, sha, output / "grade"
                )
            row = {
                "policy_name": cell["policy_name"],
                "budget": cell["budget_completion_tokens"],
                "action": cell["action"],
                "post_gate": disposition,
                "usage": asdict(usage),
                "model_requests": calls,
                "patch_sha256": sha,
                "grade_reused": reused,
                "resolved": scores[sha]["resolved"],
                "checkpoint_sha256": cell["checkpoint_sha256"],
            }
            write_json(output / "receipt.json", row)
            rows.append(row)
    write_json(stage / "completed_panel.json", {"rows": rows})


def execute(instance: str, expected: str) -> dict:
    load(instance, expected)
    root = ROOT / instance
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    server = root / "terminal_server"
    log = server / f"{MODEL_KEY}.requests.jsonl"
    final = {"status": "UNSCORED_TERMINAL_PANEL"}
    try:
        model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
        if model["revision"] != REVISION or model["model_id"] != MODEL:
            raise ValueError("Unexpected pinned model identity")
        snapshot = resolve_model_source(
            MODEL_KEY,
            model,
            read(Path("artifacts/local_models.json")),
            read(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = decoder.start_server(
                repository=Path.cwd(),
                distribution=DISTRO,
                model_key=MODEL_KEY,
                stack=stack,
                model_snapshot=snapshot,
                served_model_name=MODEL,
                port=PORT,
                context_tokens=CONTEXT,
                server_root=server,
            )
            try:
                runtime._wait_for_model(f"http://127.0.0.1:{PORT}/v1", MODEL, process, 360)
                with (root / "terminal_worker.log").open("xb") as stream:
                    subprocess.run(
                        [
                            "wsl.exe",
                            "-d",
                            DISTRO,
                            "--cd",
                            runtime._wsl_path(Path.cwd()),
                            "env",
                            "PYTHONPATH=.:src:scripts",
                            ".venv-agents-wsl/bin/python",
                            "-m",
                            "scripts.run_rq3_v2_terminal_study",
                            "--worker",
                            instance,
                            "--expected",
                            expected,
                        ],
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=1800,
                    )
            finally:
                decoder.stop_server(process, pid, DISTRO, MODEL_KEY)
        rows = read(root / "terminal_arms" / "completed_panel.json")["rows"]
        totals = request_log_usage(log)
        if (
            len(rows) != 21
            or totals["requests"] != sum(r["model_requests"] for r in rows)
            or any(
                totals[f"primary_{key}_tokens"] != sum(r["usage"][f"{key}_tokens"] for r in rows)
                for key in ("input", "output")
            )
        ):
            raise ValueError("Terminal arm counts and settled request costs do not reconcile")
        final.update(
            status="SCORED_TERMINAL_PANEL",
            scored_terminal_cells=21,
            resolved=sum(r["resolved"] for r in rows),
        )
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError) as exc:
        final["error"] = f"{type(exc).__name__}: {exc}"
    if log.is_file():
        final["server_usage"] = request_log_usage(log)
        final["server_log_sha256"] = digest(log.read_bytes())
    write_json(
        root / "terminal_acceptance.json",
        final
        | {
            "instance_id": instance,
            "manifest_sha256": expected,
            "completed_at_utc": now(),
        },
    )
    return final


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze", metavar="INSTANCE")
    modes.add_argument("--execute", metavar="INSTANCE")
    modes.add_argument("--worker", metavar="INSTANCE")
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
