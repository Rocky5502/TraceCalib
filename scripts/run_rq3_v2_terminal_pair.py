"""Exercise structured paired continuation from the excluded native RQ3 terminal prefix."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from scripts import run_rq3_pro_v2_structured_pair as decoder
from scripts import run_scientific_pilot as runtime
from scripts.preflight_rq3_pro_v2_checkpoint import BASE, docker, start_isolated
from scripts.reprobe_rq3_v2_native_prefix import AUDIT as MEASUREMENT
from scripts.reprobe_rq3_v2_native_prefix import OUT as MEASURED_ROOT
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_action_admission_gate import canonical, digest, now
from scripts.run_rq3_pro_v2_live_pair import (
    COMMAND,
    DISTRO,
    MODEL,
    MODEL_KEY,
    PORT,
    PROBE_FILE,
    REVISION,
    SCOPE,
    write_json,
)
from scripts.run_rq3_v2_native_baseline import AUDIT as NATIVE
from scripts.run_rq3_v2_native_baseline import ROOT as NATIVE_ROOT
from tracecalib.config import load_yaml
from tracecalib.control.rq3 import ResourceUsage
from tracecalib.control.rq3_action_recovery import ActionAdmission, ActionReply, admit_action
from tracecalib.control.rq3_single_action import recovery_wire_text
from tracecalib.instrumentation.uncertainty import request_log_usage
from tracecalib.providers.chat_messages import mistral_alternating_messages

SOURCE = Path("scripts/run_rq3_v2_terminal_pair.py")
FROZEN = Path("artifacts/protocol_amendments/rq3-v2-terminal-pair-v1.json")
AUDIT = Path("artifacts/audits/rq3_v2_terminal_pair_v1.json")
ROOT = Path("artifacts/private/rq3_v2/terminal_pair_v1")
PRIOR_PAIR = Path("artifacts/audits/rq3_pro_v2_structured_live_pair_v1.json")
GRADING = Path("artifacts/audits/rq3_v2_candidate_grader_control.json")
RAW = NATIVE_ROOT / "native_trajectory.json"
FEATURES = MEASURED_ROOT / "frozen_policy_features.json"
ORIGINAL_READS = (
    'grep -r "constructed" /app/',
    'grep -r "constructed" /app/ | grep -v "docs"',
    'grep -r "constructed" /app/ | grep -v "docs" | grep "keyed_groups"',
)
CONTEXT = 32_768
ACTION_SECONDS = 10
TIMEOUT = 120
REQUEST = ResourceUsage(input_tokens=CONTEXT, output_tokens=512, wall_seconds=TIMEOUT + 5)
INPUTS = (
    SOURCE,
    SCOPE,
    RAW,
    FEATURES,
    NATIVE,
    MEASUREMENT,
    PRIOR_PAIR,
    GRADING,
    Path("scripts/preflight_rq3_pro_v2_checkpoint.py"),
    Path("scripts/run_rq3_pro_v2_structured_pair.py"),
    Path("scripts/serve_rq3_single_action.py"),
    Path("scripts/serve_local_openai.py"),
    Path("src/tracecalib/control/rq3_single_action.py"),
    Path("src/tracecalib/control/rq3_action_recovery.py"),
    Path("src/tracecalib/providers/chat_messages.py"),
    Path("configs/models.yaml"),
    decoder.CONTRACT,
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def verified_terminal_messages() -> list[dict]:
    native, measured = read_json(NATIVE), read_json(MEASUREMENT)
    if (
        digest(RAW.read_bytes()) != native["native"]["native_trajectory_sha256"]
        or digest(FEATURES.read_bytes()) != measured["private_features_sha256"]
        or measured["status"] != "PASS_EXCLUDED_CORRECTED_NATIVE_PREFIX"
    ):
        raise ValueError("Missing hash-verified excluded native trajectory or features")
    messages = read_json(RAW)["messages"]
    commands = tuple(
        row["command"] for msg in messages for row in msg.get("extra", {}).get("actions", [])
    )
    exit_message = messages[-1]
    if (
        commands != ORIGINAL_READS
        or len(commands) != native["native"]["dispatched_actions"]
        or exit_message["role"] != "exit"
        or exit_message["extra"]["exit_status"] != "LimitsExceeded"
        or exit_message["extra"]["submission"]
    ):
        raise ValueError(
            "Only the recorded read-only excluded trajectory can reuse a pristine image"
        )
    return messages


def freeze() -> str:
    if FROZEN.exists() or ROOT.exists() or AUDIT.exists():
        raise ValueError("This excluded terminal pair already has a freeze or attempt")
    messages = verified_terminal_messages()
    fixture = read_json(SCOPE)["feasibility_fixture"]
    if not fixture["exclude_from_study_cohort"]:
        raise ValueError("Expected an excluded feasibility fixture")
    write_json(
        FROZEN,
        {
            "status": "FROZEN_EXCLUDED_TERMINAL_PAIR_ONLY",
            "created_at_utc": now(),
            "fixture": fixture,
            "model": MODEL,
            "revision": REVISION,
            "seed": 20260825,
            "source_terminal_chat_sha256": digest(
                canonical(mistral_alternating_messages(messages)[0])
            ),
            "source_online_features_sha256": digest(FEATURES.read_bytes()),
            "fixture_command": COMMAND,
            "first_attempt_max_tokens_fault_injection": 2,
            "request_reservation": asdict(REQUEST),
            "action_wall_seconds": ACTION_SECONDS,
            "branches": {"treatment_shape": 1024, "control_shape": 1024, "budget_stop": 512},
            "control_patch_receipt_sha256": digest(GRADING.read_bytes()),
            "input_sha256": {path.as_posix(): digest(path.read_bytes()) for path in INPUTS},
            "study_cells_allowed": 0,
        },
    )
    return digest(FROZEN.read_bytes())


def request_branch(
    client: httpx.Client,
    frozen: dict,
    name: str,
    messages: list[dict],
    output_tokens: int,
) -> tuple[ActionAdmission, list[dict], ResourceUsage]:
    base = [
        *messages,
        {
            "role": "user",
            "content": (
                "This is an isolated measurement of one continuation step. Return exactly one JSON "
                "object whose command field copies this exact scratch check, "
                "with no other action:\n"
                + frozen["fixture_command"]
            ),
        },
    ]
    rows = []

    def query(notice: str | None, limit: int) -> ActionReply:
        attempt = len(rows) + 1
        sent = base if notice is None else [*base, {"role": "user", "content": decoder.RETRY}]
        payload = {
            "model": MODEL,
            "messages": mistral_alternating_messages(sent)[0],
            "max_tokens": frozen["first_attempt_max_tokens_fault_injection"]
            if notice is None
            else limit,
            "seed": frozen["seed"],
            "temperature": 0.0,
            "n": 1,
        }
        row = {
            "attempt": attempt,
            "request_sha256": digest(canonical(payload)),
            "retry": bool(notice),
        }
        row_path = ROOT / f"{name}-attempt-{attempt}.json"
        write_json(row_path, row | {"state": "reserved"})
        started = time.monotonic()
        try:
            response = client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            [choice] = data["choices"]
            tokens = (data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"])
            content, finish = choice["message"]["content"], choice["finish_reason"]
            if (
                data["model"] != MODEL
                or not isinstance(content, str)
                or any(type(value) is not int or value < 1 for value in tokens)
            ):
                raise ValueError("Malformed structured completion receipt")
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            rows.append(row | {"state": "unsettled", "error_type": type(exc).__name__})
            return ActionReply("", None, None, False)
        usage = ResourceUsage(
            input_tokens=tokens[0],
            output_tokens=tokens[1],
            wall_seconds=time.monotonic() - started,
        )
        write_json(ROOT / f"{name}-response-{attempt}.json", data)
        rows.append(row | {"state": "settled", "finish_reason": finish, "usage": asdict(usage)})
        return ActionReply(recovery_wire_text(content, finish), finish, usage)

    budget = ResourceUsage(
        input_tokens=2 * REQUEST.input_tokens,
        output_tokens=output_tokens,
        wall_seconds=2 * REQUEST.wall_seconds + ACTION_SECONDS,
        tests=1,
    )
    admission = admit_action(budget, lambda _: REQUEST, query)
    return admission, rows, budget


def run_pair(frozen: dict, messages: list[dict], server_log: Path) -> dict:
    fixture = frozen["fixture"]
    grade = read_json(GRADING)
    previous = read_json(PRIOR_PAIR)
    prior_patch = previous["arms"][0]["patch_sha256"]
    if (
        grade["candidate_sha256"] != prior_patch
        or grade["image"] != fixture["image"]
        or grade["base_commit"] != fixture["base_commit"]
        or grade["reward"] != 0
        or digest(GRADING.read_bytes()) != frozen["control_patch_receipt_sha256"]
    ):
        raise ValueError("Excluded scratch grader is outside the frozen terminal fixture")
    branches = []
    with ExitStack() as stack, httpx.Client(timeout=TIMEOUT, trust_env=False) as client:
        source = start_isolated(stack, fixture["image"])
        baseline = docker("exec", source, "/bin/bash", "-c", BASE)
        if baseline.splitlines() != ["/app", fixture["base_commit"]]:
            raise ValueError(
                "Reconstructed read-only fixture does not start on the pinned clean base"
            )
        snapshot = docker("commit", source, timeout=180)
        stack.callback(docker, "image", "rm", snapshot)
        for name, budget_tokens in frozen["branches"].items():
            with ExitStack() as branch_stack:
                cid = start_isolated(branch_stack, snapshot)
                if (
                    docker("inspect", "--format", "{{.Image}}", cid) != snapshot
                    or docker("exec", cid, "/bin/bash", "-c", BASE) != baseline
                ):
                    raise ValueError("Branch filesystem differs before continuation")
                admission, rows, budget = request_branch(
                    client, frozen, name, messages, budget_tokens
                )
                result = {
                    "name": name,
                    "budget": asdict(budget),
                    "admission": admission.status,
                    "attempts": [asdict(row) for row in admission.attempts],
                    "requests": rows,
                    "terminal_chat_sha256": frozen["source_terminal_chat_sha256"],
                    "online_features_sha256": frozen["source_online_features_sha256"],
                    "filesystem_image": snapshot,
                    "usage": asdict(admission.usage),
                }
                write_json(ROOT / f"{name}-admission.json", result)
                if budget_tokens == 512:
                    if admission.status != "BUDGET_EXHAUSTED" or len(rows) != 1:
                        raise ValueError("Bounded low-budget branch did not stop before a retry")
                    if docker("exec", cid, "/bin/bash", "-c", BASE) != baseline:
                        raise ValueError("Stopped branch filesystem changed")
                else:
                    if (
                        admission.command != frozen["fixture_command"]
                        or len(rows) != 2
                        or rows[0]["finish_reason"] != "length"
                        or admission.usage.wall_seconds + ACTION_SECONDS > budget.wall_seconds
                    ):
                        raise ValueError(
                            "Expected a charged truncation followed by one admitted action"
                        )
                    started = time.monotonic()
                    docker(
                        "exec",
                        "-w",
                        "/app",
                        cid,
                        "/bin/bash",
                        "-c",
                        admission.command,
                        timeout=ACTION_SECONDS,
                    )
                    elapsed = time.monotonic() - started
                    patch = docker(
                        "exec", "-w", "/app", cid, "git", "diff", "--cached", "--", PROBE_FILE
                    )
                    patch_bytes = (patch + "\n").encode()
                    (ROOT / f"{name}.diff").write_bytes(patch_bytes)
                    if digest(patch_bytes) != prior_patch or elapsed > ACTION_SECONDS:
                        raise ValueError(
                            "Scratch patch or elapsed command time requires separate grading"
                        )
                    result.update(
                        patch_sha256=prior_patch,
                        cached_verifier_reward=grade["reward"],
                        usage=asdict(
                            replace(
                                admission.usage,
                                tests=1,
                                wall_seconds=admission.usage.wall_seconds + elapsed,
                            )
                        ),
                    )
                    if docker("exec", source, "/bin/bash", "-c", BASE) != baseline:
                        raise ValueError("Continuation modified its source workspace")
                branches.append(result)
                write_json(ROOT / f"{name}-closure.json", result)
    left, right, stopped = branches
    if [r["request_sha256"] for r in left["requests"]] != [
        r["request_sha256"] for r in right["requests"]
    ] or stopped["requests"][0]["request_sha256"] != left["requests"][0]["request_sha256"]:
        raise ValueError("Arm labels changed the common prompt or format-retry contract")
    totals = request_log_usage(server_log)
    if totals["requests"] != 5 or any(
        totals[f"primary_{key}_tokens"]
        != sum(branch["usage"][f"{key}_tokens"] for branch in branches)
        for key in ("input", "output")
    ):
        raise ValueError("Paired branch resource costs differ from the server log")
    return {
        "status": "PASS_EXCLUDED_TERMINAL_PAIRED_CONTINUATION",
        "branches": branches,
        "server_usage": totals,
        "matching_branch_patches": True,
        "source_workspace_unchanged": True,
    }


def execute(expected: str) -> dict:
    if digest(FROZEN.read_bytes()) != expected or AUDIT.exists():
        raise ValueError("Expected the exact unused terminal-pair freeze")
    frozen = read_json(FROZEN)
    if frozen["status"] != "FROZEN_EXCLUDED_TERMINAL_PAIR_ONLY" or any(
        digest(Path(path).read_bytes()) != expected
        for path, expected in frozen["input_sha256"].items()
    ):
        raise ValueError("Frozen terminal-pair inputs changed")
    messages = verified_terminal_messages()
    if (
        digest(canonical(mistral_alternating_messages(messages)[0]))
        != frozen["source_terminal_chat_sha256"]
    ):
        raise ValueError("Paired terminal chat differs from the frozen projection")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    ROOT.mkdir(parents=True, exist_ok=False)
    server = ROOT / "server"
    log = server / f"{MODEL_KEY}.requests.jsonl"
    result = {"status": "FAIL_EXCLUDED_TERMINAL_PAIRED_CONTINUATION"}
    try:
        model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
        if model["model_id"] != MODEL or model["revision"] != REVISION:
            raise ValueError("Unexpected model identity")
        snapshot = resolve_model_source(
            MODEL_KEY,
            model,
            read_json(Path("artifacts/local_models.json")),
            read_json(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = decoder.start_server(
                repository=Path.cwd(),
                distribution=DISTRO,
                model_key=MODEL_KEY,
                served_model_name=MODEL,
                model_snapshot=snapshot,
                port=PORT,
                context_tokens=CONTEXT,
                stack=stack,
                server_root=server,
            )
            try:
                runtime._wait_for_model(f"http://127.0.0.1:{PORT}/v1", MODEL, process, 360)
                result = run_pair(frozen, messages, log)
            finally:
                decoder.stop_server(process, pid, DISTRO, MODEL_KEY)
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    if log.is_file():
        result["server_log_sha256"] = digest(log.read_bytes())
        result.setdefault("server_usage", request_log_usage(log))
    result.update(
        completed_at_utc=now(),
        manifest_sha256=expected,
        study_cells=0,
        external_api_calls=0,
        prior_native_agent_rerun=False,
    )
    write_json(AUDIT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    if args.freeze:
        print(freeze())
    else:
        outcome = execute(args.execute)["status"]
        print(outcome)
        raise SystemExit(int(not outcome.startswith("PASS_")))
