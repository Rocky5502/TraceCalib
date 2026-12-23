"""Run the next frozen cohort baseline using the accepted native capture runtime."""

from __future__ import annotations

import argparse
import socket
import subprocess
from contextlib import ExitStack
from pathlib import Path

import httpx

from scripts import run_rq3_v2_cohort_baseline as baseline
from scripts import run_scientific_pilot as runtime
from scripts.reconcile_rq3_v2_collection_failure import RECEIPT as RECONCILED
from scripts.run_full_study import resolve_model_source
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage

SCOPE_HOLD = Path("artifacts/audits/rq3_v2_fourth_task_execution_hold.json")


def check_predecessor(prior: Path) -> None:
    attempt = prior / "acceptance.json"
    if baseline.read(attempt)["status"] == "SCORED_FROZEN_BASELINE":
        return
    if RECONCILED.is_file():
        ledger = baseline.read(RECONCILED)
        if (
            ledger["instance_id"] == prior.name
            and ledger["status"] == "SCORED_FROZEN_BASELINE"
            and ledger["before_sha256"] == baseline.digest(attempt.read_bytes())
            and ledger["reward"] == 0
        ):
            return
    raise ValueError("The earlier attempt must be reconciled before moving to a new task")


def execute(availability: Path) -> dict:
    image = baseline.read(availability)
    frozen_path = baseline.FROZEN
    expected = baseline.digest(frozen_path.read_bytes())
    first, *following = baseline.read(frozen_path)["task_order"]
    first_root = baseline.ROOT / first
    if (
        baseline.read(first_root / "terminal_recovery_acceptance.json")["status"]
        != "SCORED_TERMINAL_PANEL"
    ):
        raise ValueError("The first terminal panel must be accepted before cohort continuation")
    hold = baseline.read(SCOPE_HOLD)
    for instance in following:
        prior = baseline.ROOT / instance
        if instance == hold["instance_id"] and not prior.exists():
            _, _, prompt = baseline.exact_inputs(instance, expected)
            if (
                hold["status"] != "PENDING_DEFENSIVE_EXECUTION_PROTOCOL"
                or hold["excluded_from_frozen_cohort"]
                or baseline.digest(prompt.read_bytes()) != hold["prompt_sha256"]
            ):
                raise ValueError("The pending defensive-scope hold does not match the frozen task")
            continue
        if not prior.exists():
            break
        check_predecessor(prior)
    else:
        raise ValueError("All frozen cohort baselines are accounted for")
    frozen, task, _ = baseline.exact_inputs(instance, expected)
    if (
        image["status"] != "PASS_CACHED_COHORT_IMAGE_ONLY"
        or image["instance_id"] != instance
        or image["cohort_sha256"] != baseline.digest(baseline.COHORT.read_bytes())
        or image["base_commit"] != task["base_commit"]
        or image["image"] != f"{baseline.REPOSITORY}@{task['image_digest']}"
    ):
        raise ValueError("The next planned image is unavailable or lacks its scope receipt")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", baseline.PORT))
    out = baseline.ROOT / instance
    out.mkdir(exist_ok=False)
    server = out / "server"
    log = server / f"{baseline.MODEL_KEY}.requests.jsonl"
    result = {"status": "UNSCORED_BASELINE_ATTEMPT", "study_cells": 0}
    try:
        model = load_yaml("configs/models.yaml")["local_models"][baseline.MODEL_KEY]
        if model["model_id"] != baseline.MODEL or model["revision"] != baseline.REVISION:
            raise ValueError("Unexpected model identity")
        source = resolve_model_source(
            baseline.MODEL_KEY,
            model,
            baseline.read(Path("artifacts/local_models.json")),
            baseline.read(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=Path.cwd(),
                distribution=baseline.DISTRO,
                model_key=baseline.MODEL_KEY,
                served_model_name=baseline.MODEL,
                model_snapshot=source,
                port=baseline.PORT,
                context_tokens=baseline.CONTEXT,
                stack=stack,
                server_root=server,
                record_token_uncertainty=True,
                uncertainty_samples=frozen["samples_per_probe"],
            )
            try:
                runtime._wait_for_model(
                    f"http://127.0.0.1:{baseline.PORT}/v1",
                    baseline.MODEL,
                    process,
                    360,
                )
                baseline.wsl("worker", instance, expected)
                result.update(baseline.measure(instance, expected))
            finally:
                runtime._stop_server(process, pid, baseline.DISTRO, baseline.MODEL_KEY)
        baseline.wsl("grade", instance, expected)
        result.update(
            status="SCORED_FROZEN_BASELINE",
            study_cells=1,
            native=baseline.read(out / "native_receipt.json"),
            resolved=baseline.read(out / "offline_grade.json")["resolved"],
        )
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
        result.setdefault("usage_including_probes", request_log_usage(log))
        result["request_log_sha256"] = baseline.digest(log.read_bytes())
    result.update(
        instance_id=instance,
        policy="always_continue",
        added_budget=0,
        freeze_sha256=expected,
        image_receipt_sha256=baseline.digest(availability.read_bytes()),
        completed_at_utc=baseline.now(),
    )
    baseline.write_json(out / "acceptance.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verified-image", required=True, type=Path)
    args = cli.parse_args()
    result = execute(args.verified_image)
    print(result["status"])
    raise SystemExit(int(result["study_cells"] != 1))
