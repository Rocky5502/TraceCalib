"""Remeasure four authorized Llama prefixes without repeating native inference."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as parquet

from scripts import continue_rq5_llama_mini as blocks
from scripts import run_rq5_llama_mini_extension as runner
from scripts.audit_rq5_llama_transport_smoke import audit_run
from scripts.run_rq3_action_admission_gate import digest, now
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.config import load_yaml
from tracecalib.features.prefix import CHECKPOINTS, assert_outcome_blind, read_trace
from tracecalib.instrumentation.confidence import confidence_prompt, run_confidence_probes
from tracecalib.instrumentation.uncertainty import (
    attach_response_uncertainty,
    request_log_usage,
    validate_uncertainty_coverage,
)
from tracecalib.pilot.conditions import apply_condition, load_condition_manifest

AMENDMENTS = Path("artifacts/protocol_amendments")
STEM = "rq5-llama-native-format-probe-recovery-v1"
CANDIDATE = AMENDMENTS / f"{STEM}.candidate.json"
APPROVAL = AMENDMENTS / f"{STEM}.approved.json"
EXPECTED = "5274b323a70f20ddc3f79d1fd5ad1a062dfc25b95e091c6ed429eb5c54551f06"
AUDITS = Path("artifacts/audits")
DIAGNOSIS = AUDITS / "rq5_llama_mini_native_format_coverage_20261205.json"
AUDIT = AUDITS / "rq5_llama_mini_format_recovery_v1.json"
OUT = Path("artifacts/private/rq5_llama_mini/recovery_v1")
DATASET = Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
KEY = runner.MODEL_KEY
BASE_URL = f"http://127.0.0.1:{runner.PORT}/v1"


def sha(path: Path) -> str:
    return runner.runtime._sha256(path)


def write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def log_subset(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def prompt_hashes(problem: str, events: list) -> list[str]:
    return [
        digest(
            json.dumps(
                confidence_prompt(problem, events, point), ensure_ascii=False, sort_keys=True
            ).encode()
        )
        for point in CHECKPOINTS
    ]


def recover(spec: dict) -> dict:
    batch = spec["batch"]
    freeze, audit_path, root = blocks.paths(batch)
    manifest, audit = runner.load(freeze), runner.load(audit_path)
    path = root / spec["run_id"]
    paths = {
        path / "native_trajectory.json": spec["native_sha256"],
        path / "normalized_trace.jsonl": spec["trace_sha256"],
        path / "run_record.json": spec["run_record_sha256"],
        root / "server" / f"{KEY}.requests.jsonl": spec["full_server_log_sha256"],
        DATASET: manifest["input_sha256"][DATASET.as_posix()],
    }
    if (
        any(sha(p) != expected for p, expected in paths.items())
        or audit["manifest_sha256"] != sha(freeze)
        or manifest["model_id"] != MODEL
        or manifest["revision"] != REVISION
    ):
        raise ValueError("Preserved run evidence or model identity changed")
    [cell] = [row for row in manifest["cells"] if row["cell_id"] == spec["run_id"]]
    [old_row] = [row for row in audit["rows"] if row["run_id"] == spec["run_id"]]
    record = runner.load(path / "run_record.json")
    if (
        cell["condition"] != spec["condition"]
        or record["condition"] != cell["condition"]
        or record["seed"] != manifest["seed"]
        or spec["was_accepted"] != old_row["accepted"]
    ):
        raise ValueError("Run is outside the authorized frozen cell")
    [instance] = parquet.read_table(
        DATASET, filters=[("instance_id", "=", cell["instance_id"])]
    ).to_pylist()
    condition = None
    if cell["condition"] != "clean":
        [name] = [
            name
            for name, value in manifest["input_sha256"].items()
            if value == record["condition_manifest_sha256"]
        ]
        condition_path = Path(name)
        if sha(condition_path) != record["condition_manifest_sha256"]:
            raise ValueError("Historical issue transformation changed")
        condition = load_condition_manifest(condition_path)
    item, _ = apply_condition(instance, cell["condition"], condition)
    problem = item["problem_statement"]
    adapter = MiniSweAgentAdapter(
        AdapterContext(
            record["run_id"],
            record["task_id"],
            record["repository"],
            record["agent_id"],
            MODEL,
            record["provider"],
            record["seed"],
        )
    )
    native = runner.load(path / "native_trajectory.json")["messages"]
    restored = recover_format_rejections(native)
    if len(restored) - len(native) != spec["confirmed_format_rejects"]:
        raise ValueError("Restored rejection count differs from the frozen audit")
    events = adapter.normalize_messages(restored)
    old_events = [
        event
        for event in read_trace(path / "normalized_trace.jsonl")
        if not event.metadata.get("measurement_only")
    ]
    start = datetime.fromisoformat(record["requested_at_utc"])
    end = datetime.fromisoformat(record["completed_at_utc"])
    rows = [
        row
        for row in jsonl(root / "server" / f"{KEY}.requests.jsonl")
        if start <= datetime.fromisoformat(row["captured_at_utc"]) <= end
    ]
    native_rows = [row for row in rows if not row["sample_uncertainty_requested"]]
    old_probes = [row for row in rows if row["sample_uncertainty_requested"]]
    corrected = prompt_hashes(problem, events)
    old_prompts = prompt_hashes(problem, old_events)
    if (
        any(row["revision"] != REVISION for row in rows)
        or len(rows) != spec["native_requests_receipt_verified"] + len(CHECKPOINTS)
        or [row["messages_sha256"] for row in old_probes] != old_prompts
        or any(a == b for a, b in zip(corrected, old_prompts, strict=True))
        or rows != [*native_rows, *old_probes]
    ):
        raise ValueError("Historical probe inputs or native request window failed to reconcile")
    with TemporaryDirectory() as tmp:
        log, old = Path(tmp) / "native.jsonl", Path(tmp) / "old-probes.jsonl"
        log_subset(log, native_rows)
        log_subset(old, old_probes)
        verify_native_receipts(events, log, spec["native_requests_receipt_verified"])
        events, attachment = attach_response_uncertainty(events, log)
        if attachment["missing_response_events"]:
            raise ValueError("Native uncertainty receipts are incomplete")
        native_usage, obsolete_usage = request_log_usage(log), request_log_usage(old)
    assert_outcome_blind(events)
    prediction = path / "prediction.json"
    [pred] = json.loads(prediction.read_bytes())
    if (
        pred["instance_id"] != cell["instance_id"]
        or pred["model_name_or_path"] != MODEL
        or digest(pred["model_patch"].encode()) != record["submission_sha256"]
    ):
        raise ValueError("The preserved native patch differs from the scored candidate")
    return {
        "spec": spec,
        "root": path,
        "record": record,
        "events": events,
        "problem": problem,
        "hashes": corrected,
        "native_usage": native_usage,
        "obsolete_usage": obsolete_usage,
        "prior_audit": old_row,
        "freeze": manifest,
    }


def validated() -> list[dict]:
    rule, approval = runner.load(CANDIDATE), runner.load(APPROVAL)
    if (
        sha(CANDIDATE) != EXPECTED
        or approval["status"] != "AUTHORIZED_LOCAL_PROBE_RECOVERY"
        or approval["candidate_sha256"] != EXPECTED
        or sha(DIAGNOSIS) != rule["evidence_sha256"]
        or rule["authorized_model_if_approved"] != f"{MODEL}@{REVISION}"
        or rule["maximum_native_agent_requests_for_recovery"] != 0
        or rule["provider_usd_or_cny_authorized"] != 0
    ):
        raise ValueError("The exact approved local-only recovery is required")
    specs = runner.load(DIAGNOSIS)["affected_runs"]
    if len(specs) * len(CHECKPOINTS) != rule["maximum_logical_probe_requests"]:
        raise ValueError("Incorrect logical-probe cap")
    return [recover(spec) for spec in specs]


def measure(item: dict, offset: int, shared: Path) -> dict:
    spec, record, events = item["spec"], item["record"], item["events"]
    directory = OUT / spec["run_id"]
    directory.mkdir(exist_ok=False)
    measured, results = run_confidence_probes(
        events=events,
        problem_statement=item["problem"],
        base_url=BASE_URL,
        model=MODEL,
        seed=record["seed"],
    )
    log = directory / "corrected_probe_requests.jsonl"
    log.write_bytes(shared.read_bytes()[offset:])
    rows = jsonl(log)
    probes, attachment = attach_response_uncertainty(measured[len(events) :], log)
    combined = [*events, *probes]
    coverage = validate_uncertainty_coverage(combined)
    if (
        [row["messages_sha256"] for row in rows] != item["hashes"]
        or [probe.checkpoint for probe in results] != list(CHECKPOINTS)
        or attachment["missing_response_events"]
        or coverage["missing_token_metric_events"]
        or coverage["incomplete_checkpoint_probe_events"]
    ):
        raise ValueError("Corrected probes failed ordered coverage or prompt reconciliation")
    for row, probe in zip(rows, results, strict=True):
        if (
            row["revision"] != REVISION
            or not row["sample_uncertainty_requested"]
            or row["instrumentation_n"] != 4
            or row["input_tokens"] != probe.input_tokens
            or row["output_tokens"] != probe.output_tokens
            or row["choice_metrics"][0]["content_sha256"] != probe.response_sha256
        ):
            raise ValueError("Corrected probe receipt mismatch")
    trace = directory / "normalized_trace.jsonl"
    trace.write_text(
        "".join(event.model_dump_json() + "\n" for event in combined), encoding="utf-8"
    )
    probe_usage = request_log_usage(log)
    usage = {name: total + probe_usage[name] for name, total in item["native_usage"].items()}
    attachment = {
        "response_events": coverage["genuine_response_events"] + len(probes),
        "enriched_response_events": coverage["genuine_response_events"] + len(probes),
        "missing_response_events": 0,
    }
    corrected = record | {
        "trace_path": str(trace),
        "prediction_path": str(directory / "prediction.json"),
        "input_tokens": usage["instrumentation_input_tokens"],
        "output_tokens": usage["instrumentation_output_tokens"],
        "uncertainty_instrumentation_usage": usage,
        "uncertainty_attachment": attachment,
        "uncertainty_coverage": coverage,
        "confidence_probe_count": len(probes),
    }
    (directory / "prediction.json").write_bytes((item["root"] / "prediction.json").read_bytes())
    write(directory / "run_record.json", corrected)
    return {
        "run_id": spec["run_id"],
        "batch": spec["batch"],
        "condition": spec["condition"],
        "original_run_record_sha256": spec["run_record_sha256"],
        "original_trace_sha256": spec["trace_sha256"],
        "restored_trace_sha256": sha(trace),
        "probe_log_sha256": sha(log),
        "corrected_probe_usage": probe_usage,
        "native_usage": item["native_usage"],
        "obsolete_probe_overhead": item["obsolete_usage"],
        "corrected_usage": usage,
        "native_requests_added": 0,
        "logical_probes_added": len(probes),
        "amendment_sha256": EXPECTED,
        "approval_sha256": sha(APPROVAL),
    }


def evaluate(item: dict, result: dict) -> None:
    source, record = item["root"], item["record"]
    directory = OUT / record["run_id"]
    prior = source / "evaluation/summary.json"
    if sha(source / "prediction.json") != sha(directory / "prediction.json"):
        raise ValueError("The recovery cannot alter the measured candidate")
    if item["spec"]["was_accepted"]:
        summary = runner.load(prior)
        if summary["harness_report_sha256"] != item["prior_audit"]["report_sha256"]:
            raise ValueError("The previous evaluation does not match the frozen audit")
        (directory / "evaluation").mkdir()
        (directory / "evaluation/summary.json").write_bytes(prior.read_bytes())
        result["verdict_reused"] = True
    else:
        freeze = item["freeze"]
        runner.IMAGES = tuple(freeze["image_ids"])
        if runner.image_ids() != freeze["image_ids"] or any(
            sha(p) != freeze["input_sha256"][p.as_posix()]
            for p in (runner.HARNESS, runner.RAW_CACHE)
        ):
            raise ValueError("Pending offline harness no longer matches the frozen inputs")
        cell = runner.runtime.PilotCell(
            run_id=record["run_id"],
            instance_id=record["task_id"],
            model_key=KEY,
            agent_id="mini_swe_agent",
            condition=record["condition"],
            seed=record["seed"],
        )
        (directory / "evaluation").mkdir()
        code, report = runner.runtime._run_evaluation(
            cell,
            repository=Path.cwd(),
            distribution=runner.DISTRO,
            harness_python=Path(".venv-harness-wsl/bin/python"),
            harness_dataset=runner.HARNESS,
            output_root=OUT,
            model_id=MODEL,
            timeout_seconds=1800,
            offline_cache=runner.RAW_CACHE,
            offline_adapter=runner.OFFLINE_ADAPTER,
        )
        if code or not report.is_file():
            raise ValueError("The pinned offline harness did not complete")
        subprocess.run(
            [
                sys.executable,
                "scripts/record_run_evaluation.py",
                str(report),
                "--run-dir",
                str(directory),
                "--harness-cache",
                str(runner.RAW_CACHE),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        summary = runner.load(directory / "evaluation/summary.json")
        result["verdict_reused"] = False
    if summary["harness_error"] or not (summary["completed"] or summary["empty_patch"]):
        raise ValueError("The offline harness lacks a legitimate verdict")
    trace_audit = audit_run(directory)
    if not trace_audit["passed"]:
        raise ValueError("Corrected trace failed the unchanged transport audit")
    result.update(
        resolved=summary["resolved"],
        harness_sha256=summary["harness_report_sha256"],
        record_sha256=trace_audit["record_sha256"],
        accepted=True,
    )
    write(directory / "acceptance.json", result | {"accepted_at_utc": now()})


def execute(items: list[dict]) -> None:
    model = load_yaml("configs/models.yaml")["local_models"][KEY]
    if (
        model["model_id"] != MODEL
        or model["revision"] != REVISION
        or any(
            (runner.MODEL_PATH / name).stat().st_size != size
            for name, size in items[0]["freeze"]["model_weight_file_sizes"].items()
        )
    ):
        raise ValueError("The cached Llama configuration changed")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", runner.PORT))
    if AUDIT.exists():
        raise ValueError("Existing recovery receipts must be preserved")
    OUT.mkdir(exist_ok=False)
    server = OUT / "server"
    shared = server / f"{KEY}.requests.jsonl"
    rows: list[dict] = []
    aggregate = {"status": "FAIL_CLOSED", "rows": rows}
    try:
        with ExitStack() as stack:
            process, pid = runner.runtime._start_server(
                repository=Path.cwd(),
                distribution=runner.DISTRO,
                model_key=KEY,
                served_model_name=MODEL,
                model_snapshot=runner.runtime._wsl_path(runner.MODEL_PATH),
                port=runner.PORT,
                context_tokens=32768,
                stack=stack,
                server_root=server,
                record_token_uncertainty=True,
                uncertainty_samples=4,
            )
            try:
                runner.runtime._wait_for_model(BASE_URL, MODEL, process, 360)
                if runner.load(server / f"{KEY}.provenance.json")["revision"] != REVISION:
                    raise ValueError("The served local model revision changed")
                for item in items:
                    rows.append(
                        measure(item, shared.stat().st_size if shared.exists() else 0, shared)
                    )
            finally:
                runner.runtime._stop_server(process, pid, runner.DISTRO, KEY)
        for item, result in zip(items, rows, strict=True):
            evaluate(item, result)
        aggregate["status"] = "PASS_ALL_FOUR_LLAMA_PREFIX_RECOVERIES"
    finally:
        write(
            AUDIT,
            aggregate
            | {
                "amendment_sha256": EXPECTED,
                "approval_sha256": sha(APPROVAL),
                "logical_requests_observed": len(jsonl(shared)) if shared.exists() else 0,
                "checked_at_utc": now(),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    items = validated()
    print(f"Verified {len(items)} exact original request windows and changed prefixes", flush=True)
    if args.execute:
        execute(items)
        print("PASS", flush=True)
