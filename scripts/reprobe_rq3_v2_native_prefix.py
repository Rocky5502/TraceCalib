"""Remeasure four corrected prefixes from the excluded native RQ3 run, with no agent dispatch."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
from contextlib import ExitStack
from pathlib import Path

import httpx

from scripts import run_scientific_pilot as runtime
from scripts.audit_rq3_v2_native_format_receipts import RECEIPT as RECONCILIATION
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_v2_native_baseline import (
    AUDIT as NATIVE_AUDIT,
)
from scripts.run_rq3_v2_native_baseline import (
    CONTEXT,
    DISTRO,
    MODEL,
    MODEL_KEY,
    PORT,
    PROMPT,
    REVISION,
    ROOT,
    digest,
    now,
    write_json,
)
from scripts.score_rq3_v2_online_prefix import score
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.config import load_yaml
from tracecalib.features.prefix import CHECKPOINTS, assert_outcome_blind, read_trace
from tracecalib.instrumentation.confidence import (
    CONFIDENCE_MAX_TOKENS,
    confidence_prompt,
    run_confidence_probes,
)
from tracecalib.instrumentation.schema import TraceEvent
from tracecalib.instrumentation.uncertainty import attach_response_uncertainty, request_log_usage

OUT = Path("artifacts/private/rq3_v2/native_prefix_reprobe_v1")
FROZEN = Path("artifacts/protocol_amendments/rq3-v2-native-prefix-reprobe-v1.json")
AUDIT = Path("artifacts/audits/rq3_v2_native_prefix_reprobe_v1.json")
RAW = ROOT / "native_trajectory.json"
TRACE = ROOT / "measured_trace.jsonl"
NATIVE_LOG = ROOT / "server" / f"{MODEL_KEY}.requests.jsonl"
INPUTS = (
    NATIVE_AUDIT,
    RECONCILIATION,
    RAW,
    TRACE,
    NATIVE_LOG,
    PROMPT,
    Path("scripts/reprobe_rq3_v2_native_prefix.py"),
    Path("scripts/run_rq3_v2_native_baseline.py"),
    Path("scripts/score_rq3_v2_online_prefix.py"),
    Path("scripts/serve_local_openai.py"),
    Path("scripts/run_scientific_pilot.py"),
    Path("src/tracecalib/adapters/mini_swe_agent.py"),
    Path("src/tracecalib/adapters/rq3_v2_native.py"),
    Path("src/tracecalib/instrumentation/confidence.py"),
    Path("src/tracecalib/instrumentation/uncertainty.py"),
    Path("artifacts/analysis/rq2_stage_model_v1/rq2_stage_model_lock.json"),
    Path("artifacts/frozen/rq1_models.966.json"),
    Path("configs/models.yaml"),
)


def recovered_prefix() -> list[TraceEvent]:
    attempt = json.loads(NATIVE_AUDIT.read_bytes())
    reconciliation = json.loads(RECONCILIATION.read_bytes())
    if reconciliation[
        "status"
    ] != "NATIVE_RESPONSES_RECONCILED_CHECKPOINT_REMEASUREMENT_REQUIRED" or reconciliation[
        "original_audit_sha256"
    ] != digest(NATIVE_AUDIT.read_bytes()):
        raise ValueError("The native correction receipt does not bind the original attempt")
    for path, expected in (
        (RAW, attempt["native"]["native_trajectory_sha256"]),
        (TRACE, attempt["private_trace_sha256"]),
        (NATIVE_LOG, attempt["server_log_sha256"]),
    ):
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Stored excluded baseline differs from its receipt: {path.name}")
    original = read_trace(TRACE)[0]
    native = json.loads(RAW.read_bytes())["messages"]
    adapter = MiniSweAgentAdapter(
        AdapterContext(
            run_id=original.run_id,
            task_id=original.task_id,
            repository=original.repository,
            agent_id=original.agent_id,
            model_id=MODEL,
            provider=original.provider,
            seed=original.seed,
        )
    )
    events = adapter.normalize_messages(recover_format_rejections(native))
    verify_native_receipts(events, NATIVE_LOG, reconciliation["server_baseline_requests"])
    events, attachment = attach_response_uncertainty(events, NATIVE_LOG)
    if attachment["missing_response_events"]:
        raise ValueError("Stored native response measurements are incomplete")
    assert_outcome_blind(events)
    return events


def input_hashes(events: list[TraceEvent]) -> list[str]:
    prompt = PROMPT.read_text(encoding="utf-8")
    return [
        digest(
            json.dumps(
                confidence_prompt(prompt, events, checkpoint), ensure_ascii=False, sort_keys=True
            ).encode()
        )
        for checkpoint in CHECKPOINTS
    ]


def freeze() -> str:
    if AUDIT.exists() or FROZEN.exists() or OUT.exists():
        raise ValueError("Corrected-prefix measurement is single attempt under this freeze")
    events = recovered_prefix()
    write_json(
        FROZEN,
        {
            "status": "FROZEN_CORRECTED_PREFIX_REMEASUREMENT_ONLY",
            "created_at_utc": now(),
            "model": MODEL,
            "model_revision": REVISION,
            "seed": events[0].seed,
            "samples_per_probe": 4,
            "corrected_probe_message_sha256": input_hashes(events),
            "checkpoint_values": list(CHECKPOINTS),
            "maximum_output_tokens_including_samples": len(CHECKPOINTS) * 4 * CONFIDENCE_MAX_TOKENS,
            "input_sha256": {path.as_posix(): digest(path.read_bytes()) for path in INPUTS},
            "agent_generation_calls_allowed": 0,
            "tool_actions_allowed": 0,
            "study_cells_allowed": 0,
        },
    )
    return digest(FROZEN.read_bytes())


def measure(frozen: dict, events: list[TraceEvent], log: Path) -> dict:
    measured, results = run_confidence_probes(
        events=events,
        problem_statement=PROMPT.read_text(encoding="utf-8"),
        base_url=f"http://127.0.0.1:{PORT}/v1",
        model=MODEL,
        seed=frozen["seed"],
        timeout_seconds=120,
    )
    count = len(events)
    probes, attachment = attach_response_uncertainty(measured[count:], log)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
    totals = request_log_usage(log)
    if (
        len(rows) != len(results)
        or [p.checkpoint for p in results] != frozen["checkpoint_values"]
        or [row["messages_sha256"] for row in rows] != frozen["corrected_probe_message_sha256"]
        or attachment["missing_response_events"]
        or totals["instrumentation_output_tokens"]
        > frozen["maximum_output_tokens_including_samples"]
    ):
        raise ValueError("Fresh checkpoint measurements did not match the frozen prefix receipts")
    for row, probe in zip(rows, results, strict=True):
        if (
            row["revision"] != REVISION
            or not row["sample_uncertainty_requested"]
            or row["instrumentation_n"] != frozen["samples_per_probe"]
            or row["input_tokens"] != probe.input_tokens
            or row["output_tokens"] != probe.output_tokens
            or row["choice_metrics"][0]["content_sha256"] != probe.response_sha256
        ):
            raise ValueError("Probe usage, model revision, or response did not reconcile")
    corrected = [*events, *probes]
    scored = score(corrected)
    path = OUT / "corrected_trace.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for event in corrected:
            stream.write(event.model_dump_json() + "\n")
    write_json(OUT / "frozen_policy_features.json", scored)
    return {
        "status": "PASS_EXCLUDED_CORRECTED_NATIVE_PREFIX",
        "coverage": scored["model_response_coverage"],
        "probe_token_usage": totals,
        "fresh_checkpoints": frozen["checkpoint_values"],
        "private_trace_sha256": digest(path.read_bytes()),
        "private_features_sha256": digest((OUT / "frozen_policy_features.json").read_bytes()),
    }


def execute(expected: str) -> dict:
    payload = FROZEN.read_bytes()
    if digest(payload) != expected or AUDIT.exists():
        raise ValueError("Expected the exact unused correction freeze")
    frozen = json.loads(payload)
    if frozen["status"] != "FROZEN_CORRECTED_PREFIX_REMEASUREMENT_ONLY":
        raise ValueError("Unexpected correction scope")
    for path, expected_input in frozen["input_sha256"].items():
        if digest(Path(path).read_bytes()) != expected_input:
            raise ValueError(f"Frozen correction input changed: {path}")
    events = recovered_prefix()
    if input_hashes(events) != frozen["corrected_probe_message_sha256"]:
        raise ValueError("Reconstructed checkpoint prompts differ from the freeze")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    server = OUT / "server"
    server.mkdir(parents=True, exist_ok=False)
    log = server / f"{MODEL_KEY}.requests.jsonl"
    result = {"status": "FAIL_EXCLUDED_CORRECTED_NATIVE_PREFIX"}
    try:
        model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
        if model["revision"] != REVISION or model["model_id"] != MODEL:
            raise ValueError("Unexpected Mistral identity")
        model_path = resolve_model_source(
            MODEL_KEY,
            model,
            json.loads(Path("artifacts/local_models.json").read_bytes()),
            json.loads(Path("artifacts/model_access_manifest.json").read_bytes()),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=Path.cwd(),
                distribution=DISTRO,
                model_key=MODEL_KEY,
                served_model_name=MODEL,
                model_snapshot=model_path,
                port=PORT,
                context_tokens=CONTEXT,
                stack=stack,
                server_root=server,
                record_token_uncertainty=True,
                uncertainty_samples=frozen["samples_per_probe"],
            )
            try:
                runtime._wait_for_model(f"http://127.0.0.1:{PORT}/v1", MODEL, process, 360)
                result = measure(frozen, events, log)
            finally:
                runtime._stop_server(process, pid, DISTRO, MODEL_KEY)
    except (
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
        httpx.HTTPError,
        subprocess.SubprocessError,
    ) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    if log.is_file():
        result["server_log_sha256"] = digest(log.read_bytes())
        result.setdefault("probe_token_usage", request_log_usage(log))
    result.update(
        manifest_sha256=expected,
        completed_at_utc=now(),
        study_cells=0,
        agent_generation_calls=0,
        tool_actions=0,
        external_api_calls=0,
    )
    write_json(AUDIT, result)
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
        raise SystemExit(int(not result["status"].startswith("PASS_")))
