"""Measure a bounded native Mini-SWE baseline on the excluded functional V2 task."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import httpx

from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_action_admission_gate import (
    CONTEXT,
    MODEL,
    MODEL_KEY,
    PORT,
    REVISION,
    digest,
    now,
)
from scripts.run_rq3_pro_v2_live_pair import DISTRO, DOCKER_EXE, SCOPE, write_json
from scripts.run_rq3_v2_unmasked_measurement import INPUTS as MEASUREMENT_INPUTS
from scripts.score_rq3_v2_online_prefix import score
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.config import load_yaml
from tracecalib.instrumentation.confidence import run_confidence_probes
from tracecalib.instrumentation.uncertainty import attach_response_uncertainty, request_log_usage

ROOT = Path("artifacts/private/rq3_v2/native_baseline_fixture_v1")
PROMPT = ROOT / "instruction.md"
FROZEN = Path("artifacts/protocol_amendments/rq3-v2-native-baseline-fixture-v1.json")
AUDIT = Path("artifacts/audits/rq3_v2_native_baseline_fixture_v1.json")
UPSTREAM = "https://raw.githubusercontent.com/scaleapi/SWE-bench_Pro-os"
PROMPT_BLOB = "ba0a0570fad24ba472dd03b92453348af999a23a"
AGENT = Path("external/mini-swe-agent/src/minisweagent")
CONFIG = AGENT / "config/benchmarks/swebench_backticks.yaml"
SCRIPT = Path("scripts/run_rq3_v2_native_baseline.py")
INPUTS = (
    *MEASUREMENT_INPUTS, SCRIPT, CONFIG, AGENT / "agents/default.py",
    AGENT / "models/litellm_textbased_model.py", AGENT / "models/litellm_model.py",
    AGENT / "models/utils/retry.py", AGENT / "environments/docker.py",
    Path("scripts/run_rq3_pro_v2_live_pair.py"),
    Path("scripts/preflight_rq3_pro_v2_checkpoint.py"),
    Path("scripts/preflight_rq3_pro_v2_paired_runtime.py"),
    Path("artifacts/audits/rq3_v2_candidate_grader_control.json"),
    Path("artifacts/audits/rq3_v2_unmasked_measurement_v1.json"),
)
CONSTRAINTS = (
    "\nThe working checkout is network-disabled. Work only inside that checkout. "
    "Use the available tools and installed dependencies only. "
    "Use noninteractive commands and stop after the prescribed submission.\n"
)


def freeze() -> str:
    from scripts.cache_rq3_v2_prompts import git_blob

    if FROZEN.exists() or ROOT.exists() or AUDIT.exists():
        raise ValueError("The excluded baseline fixture already has a freeze or attempt")
    scope = json.loads(SCOPE.read_bytes())
    task = scope["feasibility_fixture"]
    if not task["exclude_from_study_cohort"]:
        raise ValueError("Baseline preflight requires an excluded functional fixture")
    revision, instance = scope["harness_revision"], task["instance_id"]
    url = f"{UPSTREAM}/{revision}/v2/tasks/{instance}/instruction.md"
    response = httpx.get(url, timeout=25)
    response.raise_for_status()
    body = response.content
    if git_blob(body) != PROMPT_BLOB:
        raise ValueError("Fixture instruction did not match its pinned Git blob")
    input_hashes = {path.as_posix(): digest(path.read_bytes()) for path in INPUTS}
    ROOT.mkdir(parents=True, exist_ok=False)
    PROMPT.write_bytes(body)
    write_json(FROZEN, {
        "status": "FROZEN_EXCLUDED_NATIVE_BASELINE_ONLY", "created_at_utc": now(),
        "fixture": task, "prompt_git_blob": PROMPT_BLOB, "prompt_sha256": digest(body),
        "harness_revision": revision, "model": MODEL, "model_revision": REVISION,
        "seed": 20260825, "step_limit": 4, "native_wall_limit_seconds": 300,
        "native_max_completion_tokens": 512, "confidence_samples": 4,
        "context_tokens": CONTEXT, "input_sha256": input_hashes,
        "study_execution_allowed": False, "grading_or_intervention_allowed": False,
    })
    return digest(FROZEN.read_bytes())


def load_frozen(expected: str) -> dict:
    payload = FROZEN.read_bytes()
    if digest(payload) != expected:
        raise ValueError("Unexpected baseline fixture manifest")
    frozen = json.loads(payload)
    if frozen["status"] != "FROZEN_EXCLUDED_NATIVE_BASELINE_ONLY" or any(
        digest(Path(p).read_bytes()) != h for p, h in frozen["input_sha256"].items()
    ) or digest(PROMPT.read_bytes()) != frozen["prompt_sha256"]:
        raise ValueError("A frozen baseline fixture input changed")
    return frozen


def worker(expected: str) -> None:
    from minisweagent.agents import get_agent
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model
    from preflight_rq3_pro_v2_checkpoint import BASE, docker, start_isolated
    from preflight_rq3_pro_v2_paired_runtime import ProbeEnvironment

    frozen = load_frozen(expected)
    task = frozen["fixture"]
    native = ROOT / "native_trajectory.json"
    config = get_config_from_spec(CONFIG)
    with ExitStack() as stack:
        cid = start_isolated(stack, task["image"])
        checkout = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        if checkout != ["/app", task["base_commit"]]:
            raise ValueError("Native baseline requires the pinned pristine /app checkout")
        environment = ProbeEnvironment(cid, task["image"], checkout[0])
        model = get_model(config={
            **config["model"], "model_name": f"openai/{MODEL}",
            "model_class": "litellm_textbased", "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "custom_llm_provider": "openai", "api_base": f"http://127.0.0.1:{PORT}/v1",
                "api_key": "local-offline-placeholder", "temperature": 0, "num_retries": 0,
                "max_tokens": frozen["native_max_completion_tokens"], "seed": frozen["seed"],
                "drop_params": True, "timeout": 120,
            },
        })
        agent = get_agent(model, environment, {
            **config["agent"],
            "system_template": config["agent"]["system_template"] + CONSTRAINTS,
            "instance_template": config["agent"]["instance_template"].replace("/testbed", "/app"),
            "step_limit": frozen["step_limit"],
            "wall_time_limit_seconds": frozen["native_wall_limit_seconds"],
            "cost_limit": 0, "output_path": native,
        }, default_type="default")
        start = time.perf_counter()
        finish = agent.run(PROMPT.read_text(encoding="utf-8"))
        if agent.messages[-1]["role"] != "exit":
            raise ValueError("Native run did not produce a terminal record")
        write_json(ROOT / "native_receipt.json", {
            "exit_status": finish["exit_status"], "native_call_counter": agent.n_calls,
            "dispatched_actions": len(environment.dispatched),
            "wall_seconds": time.perf_counter() - start,
            "native_trajectory_sha256": digest(native.read_bytes()),
        })


def measure(frozen: dict, log: Path) -> dict:
    task = frozen["fixture"]
    native_path = ROOT / "native_trajectory.json"
    native = json.loads((ROOT / "native_receipt.json").read_bytes())
    if native["native_trajectory_sha256"] != digest(native_path.read_bytes()):
        raise ValueError("Native trajectory changed")
    messages = json.loads(native_path.read_bytes())["messages"]
    events = MiniSweAgentAdapter(AdapterContext(
        run_id="rq3-v2-native-baseline-fixture", task_id=task["instance_id"],
        repository=task["repo"], agent_id="mini_swe_agent", model_id=MODEL,
        provider="local_transformers", seed=frozen["seed"],
    )).normalize_messages(messages)
    baseline_usage = request_log_usage(log)
    if not 0 < baseline_usage["requests"] <= frozen["step_limit"]:
        raise ValueError("Native completion count exceeded the fixture freeze or was empty")
    measured, probes = run_confidence_probes(
        events=events, problem_statement=PROMPT.read_text(encoding="utf-8"),
        base_url=f"http://127.0.0.1:{PORT}/v1", model=MODEL, seed=frozen["seed"],
        timeout_seconds=120,
    )
    attached, attachment = attach_response_uncertainty(measured, log)
    totals = request_log_usage(log)
    if attachment["missing_response_events"] or len(probes) != 4:
        raise ValueError("Native trajectory lacks a response measurement or checkpoint probe")
    if totals["requests"] != baseline_usage["requests"] + len(probes) or any(
        totals[f"primary_{key}_tokens"] != baseline_usage[f"primary_{key}_tokens"]
        + sum(getattr(p, f"{key}_tokens") for p in probes) for key in ("input", "output")
    ):
        raise ValueError("Native and probe resources failed reconciliation")
    trace = ROOT / "measured_trace.jsonl"
    with trace.open("x", encoding="utf-8", newline="\n") as stream:
        for event in attached:
            stream.write(event.model_dump_json() + "\n")
    scored = score(attached)
    write_json(ROOT / "features.json", scored)
    return {
        "status": "PASS_EXCLUDED_NATIVE_BASELINE_MEASUREMENT", "native": native,
        "coverage": scored["model_response_coverage"], "attachment": attachment,
        "baseline_usage": baseline_usage, "usage_including_probes": totals,
        "private_trace_sha256": digest(trace.read_bytes()),
        "private_policy_input_sha256": digest((ROOT / "features.json").read_bytes()),
    }


def execute(expected: str) -> dict:
    frozen = load_frozen(expected)
    if AUDIT.exists():
        raise ValueError("The excluded baseline fixture already has an audit")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    server = ROOT / "server"
    server.mkdir(exist_ok=False)
    log = server / f"{MODEL_KEY}.requests.jsonl"
    result: dict = {"status": "FAIL_EXCLUDED_NATIVE_BASELINE_MEASUREMENT"}
    try:
        model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
        if model["revision"] != REVISION or model["model_id"] != MODEL:
            raise ValueError("Unexpected Mistral identity")
        model_path = resolve_model_source(
            MODEL_KEY, model, json.loads(Path("artifacts/local_models.json").read_bytes()),
            json.loads(Path("artifacts/model_access_manifest.json").read_bytes()),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=Path.cwd(), distribution=DISTRO, model_key=MODEL_KEY,
                served_model_name=MODEL, model_snapshot=model_path, port=PORT,
                context_tokens=CONTEXT, stack=stack, server_root=server,
                record_token_uncertainty=True, uncertainty_samples=frozen["confidence_samples"],
            )
            try:
                runtime._wait_for_model(f"http://127.0.0.1:{PORT}/v1", MODEL, process, 360)
                with (ROOT / "worker.log").open("xb") as worker_log:
                    subprocess.run([
                        "wsl.exe", "-d", DISTRO, "--cd", runtime._wsl_path(Path.cwd()), "env",
                        "PYTHONPATH=.:src:external/mini-swe-agent/src", "MSWEA_SILENT_STARTUP=1",
                        "MSWEA_GLOBAL_CONFIG_DIR=/tmp/tracecalib-rq3-v2-no-provider",
                        "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1",
                        "LITELLM_LOCAL_MODEL_COST_MAP=True",
                        f"TRACE_CALIB_RQ3_DOCKER_EXECUTABLE={DOCKER_EXE}",
                        ".venv-agents-wsl/bin/python", SCRIPT.as_posix(), "--worker", expected,
                    ], stdout=worker_log, stderr=subprocess.STDOUT, timeout=500, check=True)
                result = measure(frozen, log)
            finally:
                runtime._stop_server(process, pid, DISTRO, MODEL_KEY)
    except (OSError, RuntimeError, ValueError, httpx.HTTPError, subprocess.SubprocessError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    if log.is_file():
        result["server_log_sha256"] = digest(log.read_bytes())
        result.setdefault("usage_including_probes", request_log_usage(log))
    result.update(manifest_sha256=expected, completed_at_utc=now(), study_cells=0, external_calls=0)
    write_json(AUDIT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--worker", metavar="SHA256")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    if args.freeze:
        print(freeze())
    elif args.worker:
        worker(args.worker)
    else:
        result = execute(args.execute)
        print(result["status"])
        raise SystemExit(int(not result["status"].startswith("PASS_")))
