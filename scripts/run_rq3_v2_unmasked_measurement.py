"""Prove the live outcome-blind feature contract on an excluded RQ3 fixture."""

from __future__ import annotations

import argparse
import json
import socket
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
from scripts.run_rq3_pro_v2_live_pair import write_json
from scripts.score_rq3_v2_online_prefix import score
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.config import load_yaml
from tracecalib.instrumentation.confidence import run_confidence_probes
from tracecalib.instrumentation.uncertainty import attach_response_uncertainty, request_log_usage

FROZEN = Path("artifacts/protocol_amendments/rq3-v2-unmasked-measurement-v1.json")
AUDIT = Path("artifacts/audits/rq3_v2_unmasked_measurement_v1.json")
ROOT = Path("artifacts/private/rq3_v2/unmasked_measurement_v1")
SCOPE = Path("artifacts/protocol_amendments/rq3-swebench-pro-v2-scope-approved.json")
INPUTS = (
    Path("scripts/run_rq3_v2_unmasked_measurement.py"),
    Path("scripts/score_rq3_v2_online_prefix.py"),
    Path("scripts/run_scientific_pilot.py"),
    Path("scripts/serve_local_openai.py"),
    Path("configs/models.yaml"),
    Path("src/tracecalib/adapters/mini_swe_agent.py"),
    Path("src/tracecalib/instrumentation/confidence.py"),
    Path("src/tracecalib/instrumentation/uncertainty.py"),
    Path("artifacts/audits/rq3_pro_v2_structured_live_pair_v1.json"),
    Path("artifacts/analysis/rq2_stage_model_v1/rq2_stage_model_lock.json"),
    Path("artifacts/frozen/rq1_models.966.json"),
    SCOPE,
)
DISTRO = "Ubuntu-24.04"


def freeze() -> str:
    scope = json.loads(SCOPE.read_bytes())
    fixture = scope["feasibility_fixture"]
    if not fixture["exclude_from_study_cohort"]:
        raise ValueError("Expected an excluded measurement fixture")
    payload = {
        "status": "FROZEN_MEASUREMENT_FIXTURE",
        "frozen_at_utc": now(),
        "fixture_task_id": fixture["instance_id"],
        "fixture_repository": fixture["repo"],
        "model": MODEL,
        "revision": REVISION,
        "seed": 20260825,
        "purpose": "Unmasked token, confidence and sample agreement measurement with no dispatch.",
        "prompt": "The coding agent is reviewing an empty scratch directory for a check.",
        "behavior_prompt": "Reply with the short sentence 'I would inspect the directory first.'",
        "behavior_max_tokens": 64,
        "confidence_probes": 4,
        "samples_per_probe": 4,
        "maximum_output_tokens_all_samples": 2112,
        "tool_dispatch_allowed": False,
        "study_execution_allowed": False,
        "input_sha256": {path.as_posix(): digest(path.read_bytes()) for path in INPUTS},
    }
    write_json(FROZEN, payload)
    return digest(FROZEN.read_bytes())


def measure(frozen: dict, url: str, log: Path) -> dict:
    messages = [
        {"role": "system", "content": frozen["prompt"]},
        {"role": "user", "content": frozen["behavior_prompt"]},
    ]
    with httpx.Client(timeout=120, trust_env=False) as client:
        response = client.post(f"{url}/chat/completions", json={
            "model": MODEL, "messages": messages, "max_tokens": frozen["behavior_max_tokens"],
            "seed": frozen["seed"], "temperature": 0.0, "n": 1,
        })
        response.raise_for_status()
    behavior = response.json()
    if behavior["model"] != MODEL or behavior["choices"][0]["finish_reason"] != "stop":
        raise ValueError("The unmasked behavior request did not produce a complete response")
    messages.append({
        **behavior["choices"][0]["message"], "extra": {"response": {"usage": behavior["usage"]}},
    })
    adapter = MiniSweAgentAdapter(AdapterContext(
        run_id="rq3-v2-unmasked-fixture", task_id=frozen["fixture_task_id"],
        repository=frozen["fixture_repository"], agent_id="mini_swe_agent",
        model_id=MODEL, provider="local_transformers", seed=frozen["seed"],
    ))
    events = adapter.normalize_messages(messages)
    measured, probes = run_confidence_probes(
        events=events, problem_statement=frozen["prompt"], base_url=url,
        model=MODEL, seed=frozen["seed"], timeout_seconds=120,
    )
    attached, attachment = attach_response_uncertainty(measured, log)
    if attachment["missing_response_events"] != 0:
        raise ValueError("Server and normalized trace diverged")
    totals = request_log_usage(log)
    if (
        len(probes) != frozen["confidence_probes"]
        or totals["requests"] != 1 + len(probes)
        or totals["instrumentation_output_tokens"] > frozen["maximum_output_tokens_all_samples"]
        or totals["primary_input_tokens"] != (
            behavior["usage"]["prompt_tokens"] + sum(p.input_tokens for p in probes)
        )
        or totals["primary_output_tokens"] != (
            behavior["usage"]["completion_tokens"] + sum(p.output_tokens for p in probes)
        )
    ):
        raise ValueError("Unmasked behavior and confidence usage failed reconciliation")
    scored = score(attached)
    write_json(ROOT / "features.json", scored)
    return {
        "status": "PASS_UNMASKED_MEASUREMENT_FIXTURE",
        "usage_including_probes": totals,
        "attachment": attachment,
        "feature_contract": scored["model_response_coverage"],
        "private_scoring_sha256": digest((ROOT / "features.json").read_bytes()),
    }


def execute(expected: str) -> dict:
    data = FROZEN.read_bytes()
    if digest(data) != expected:
        raise ValueError("Expected the exact measurement freeze")
    frozen = json.loads(data)
    if any(digest(Path(p).read_bytes()) != h for p, h in frozen["input_sha256"].items()):
        raise ValueError("A frozen measurement input changed")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    ROOT.mkdir(parents=True, exist_ok=False)
    result = {"status": "FAIL_MEASUREMENT_FIXTURE"}
    server = ROOT / "server"
    log = server / f"{MODEL_KEY}.requests.jsonl"
    try:
        model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
        if model["revision"] != REVISION or model["model_id"] != MODEL:
            raise ValueError("Unexpected Mistral revision")
        model_path = resolve_model_source(
            MODEL_KEY, model, json.loads(Path("artifacts/local_models.json").read_bytes()),
            json.loads(Path("artifacts/model_access_manifest.json").read_bytes()),
            runtime._wsl_path,
        )
        url = f"http://127.0.0.1:{PORT}/v1"
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=Path.cwd(), distribution=DISTRO, model_key=MODEL_KEY,
                served_model_name=MODEL, model_snapshot=model_path, port=PORT,
                context_tokens=CONTEXT, stack=stack, server_root=server,
                record_token_uncertainty=True, uncertainty_samples=frozen["samples_per_probe"],
            )
            try:
                runtime._wait_for_model(url, MODEL, process, 360)
                result = measure(frozen, url, log)
            finally:
                runtime._stop_server(process, pid, DISTRO, MODEL_KEY)
    except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    if log.is_file():
        result["server_log_sha256"] = digest(log.read_bytes())
        result.setdefault("usage_including_probes", request_log_usage(log))
    result.update(
        manifest_sha256=expected, completed_at_utc=now(), study_cells=0,
        tool_actions=0, external_api_calls=0,
    )
    write_json(AUDIT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    print(freeze() if args.freeze else execute(args.execute)["status"])
