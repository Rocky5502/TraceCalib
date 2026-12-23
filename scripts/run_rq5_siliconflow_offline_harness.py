"""Score an admitted SiliconFlow cell in the pinned, disconnected SWE-bench evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes
from scripts.prepare_rq5_siliconflow_tranche import PREPARATION, write_json
from scripts.rq5_siliconflow_agent_wiring import MANIFEST, STATE
from scripts.rq5_siliconflow_harness_gate import read_attempt_counts, validate_candidate
from tracecalib.instrumentation.schema import RunRecord, TraceEvent

HARNESS_DATASET = "data/cache/full_study_harness_dataset.json"
RAW_CACHE = "data/cache/swebench_raw_file_cache.json"
OFFLINE_ADAPTER = "compat/swebench_offline/sitecustomize.py"
HARNESS_INPUTS = {
    HARNESS_DATASET: "451ca122ef466adb99501bf5f236951811f1bf66576af344c816f4a04facfc35",
    RAW_CACHE: "73f1946f1712fe160c500348a900329c2f35174a130d41e295bb9daa97a7ef55",
    OFFLINE_ADAPTER: "fb2959112b66d3cd7e28edefba712d618acb1f640d689bc48a366e3fc470eb74",
}


def isolate_docker(client: Any, image: str, digest: str) -> None:
    if client.images.get(image).id != digest:
        raise ValueError("Cached evaluation image differs from the prepared image")
    original_create = client.api.create_container

    def create(**kwargs: Any) -> Any:
        if kwargs.get("image") != image:
            raise ValueError("Harness attempted to use an unexpected Docker image")
        settings = dict(kwargs.get("host_config") or {})
        settings["NetworkMode"] = "none"
        kwargs.pop("networking_config", None)
        return original_create(**(kwargs | {"image": digest, "host_config": settings}))

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("Offline evaluation forbids Docker image pulls and builds")

    # DockerClient constructs fresh image/container collections on access. The
    # underlying APIClient is shared by every collection and the pinned harness.
    client.api.create_container = create
    client.api.pull = refuse
    client.api.build = refuse


def produce_report(
    *,
    image: str,
    image_id: str,
    dataset: Path,
    prediction: Path,
    instance_id: str,
    run_id: str,
    evaluation: Path,
) -> None:
    import docker
    from swebench.harness import run_evaluation

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def connect(sock: socket.socket, address: Any) -> None:
        if sock.family != socket.AF_UNIX:
            raise OSError("Offline evaluator allows only Unix-domain Docker sockets")
        original_connect(sock, address)

    def connect_ex(sock: socket.socket, address: Any) -> int:
        if sock.family != socket.AF_UNIX:
            raise OSError("Offline evaluator allows only Unix-domain Docker sockets")
        return original_connect_ex(sock, address)

    def refuse_dns(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("Offline evaluator forbids network name resolution")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.chdir(evaluation)
    with (
        patch.object(socket.socket, "connect", connect),
        patch.object(socket.socket, "connect_ex", connect_ex),
        patch.object(socket, "getaddrinfo", refuse_dns),
        patch.object(socket, "gethostbyname", refuse_dns),
        patch.object(socket, "gethostbyname_ex", refuse_dns),
        closing(docker.DockerClient(base_url="unix:///var/run/docker.sock")) as client,
    ):
        isolate_docker(client, image, image_id)
        with patch.object(docker, "from_env", return_value=client):
            run_evaluation.main(
                dataset_name=str(dataset),
                split="test",
                instance_ids=[instance_id],
                predictions_path=str(prediction),
                max_workers=1,
                force_rebuild=False,
                cache_level="instance",
                clean=False,
                open_file_limit=4096,
                run_id=run_id,
                timeout=1800,
                namespace="swebench",
                rewrite_reports=False,
                modal=False,
            )


def classify(report: dict[str, Any], instance_id: str, empty: bool) -> str:
    if report.get("submitted_ids") != [instance_id]:
        return "HARNESS_INVALID_REPORT"
    for key in ("completed_ids", "resolved_ids", "error_ids", "empty_patch_ids"):
        rows = report.get(key, [])
        if rows not in ([], [instance_id]):
            return "HARNESS_INVALID_REPORT"
    completed = set(report.get("completed_ids", []))
    resolved = set(report.get("resolved_ids", []))
    errors = set(report.get("error_ids", []))
    empty_ids = set(report.get("empty_patch_ids", []))
    if errors:
        return "HARNESS_INFRASTRUCTURE_FAILURE"
    if empty and empty_ids == {instance_id} and not completed and not resolved:
        return "SCORED_UNRESOLVED"
    if empty or empty_ids or completed != {instance_id} or resolved - completed:
        return "HARNESS_INVALID_REPORT"
    return "SCORED_RESOLVED" if resolved else "SCORED_UNRESOLVED"


def evaluate(repo: Path, run_id: str, plan_sha256: str) -> dict[str, Any]:
    raw, manifest_sha256 = checked_bytes(repo / MANIFEST)
    cells = [cell for cell in json.loads(raw)["cells"] if cell["run_id"] == run_id]
    if len(cells) != 1:
        raise ValueError("Run ID is absent or duplicated in the frozen manifest")
    cell = cells[0]
    run_dir = repo / STATE / "runs" / run_id
    record_raw = (run_dir / "run_record.json").read_bytes()
    record = json.loads(record_raw)
    RunRecord.model_validate(record)
    trace_raw = (run_dir / "normalized_trace.jsonl").read_bytes()
    trace = [
        TraceEvent.model_validate_json(line) for line in trace_raw.splitlines() if line.strip()
    ]
    prediction = run_dir / "prediction.json"
    prediction_raw = prediction.read_bytes()
    predictions = json.loads(prediction_raw)
    validate_candidate(
        cell,
        record,
        trace,
        predictions,
        *read_attempt_counts(repo / STATE / "budget.sqlite", run_id),
    )

    plan = json.loads(checked_bytes(repo / PREPARATION / "launch_plan.json", plan_sha256)[0])
    if plan["tranche_sha256"] != manifest_sha256:
        raise ValueError("Preparation plan does not bind the frozen manifest")
    for filename, expected in HARNESS_INPUTS.items():
        checked_bytes(repo / filename, expected)
    raw_cache = (repo / RAW_CACHE).resolve()
    if os.environ.get("TRACECALIB_SWEBENCH_RAW_CACHE") != str(raw_cache):
        raise ValueError("Invoke the WSL harness with the pinned raw-cache adapter configured")
    image_record = repo / "artifacts/images" / f"{cell['instance_id']}.json"
    image = json.loads(image_record.read_bytes())
    if image["manifest_digest"] != plan["image_id"]:
        raise ValueError("Prepared and recorded image digests differ")

    evaluation = (run_dir / "siliconflow_evaluation").resolve()
    evaluation.mkdir(exist_ok=False)
    report = evaluation / f"{cell['model_id'].replace('/', '__')}.{run_id}.json"
    receipt: dict[str, Any] = {
        "run_id": run_id,
        "instance_id": cell["instance_id"],
        "input_record_sha256": hashlib.sha256(record_raw).hexdigest(),
        "input_trace_sha256": hashlib.sha256(trace_raw).hexdigest(),
        "input_prediction_sha256": hashlib.sha256(prediction_raw).hexdigest(),
        "tranche_sha256": manifest_sha256,
        "prepared_plan_sha256": plan_sha256,
        "harness_input_sha256": HARNESS_INPUTS,
        "container_network": "none",
        "container_image_id": plan["image_id"],
    }
    previous = Path.cwd()
    try:
        produce_report(
            image=image["local_harness_image"],
            image_id=plan["image_id"],
            dataset=(repo / HARNESS_DATASET).resolve(),
            prediction=prediction.resolve(),
            instance_id=cell["instance_id"],
            run_id=run_id,
            evaluation=evaluation,
        )
        content = report.read_bytes()
        receipt["report_sha256"] = hashlib.sha256(content).hexdigest()
        receipt["disposition"] = classify(
            json.loads(content), cell["instance_id"], not predictions[0]["model_patch"]
        )
    except Exception as exc:
        receipt["disposition"] = "HARNESS_INFRASTRUCTURE_FAILURE"
        receipt["error_type"] = type(exc).__name__
    finally:
        os.chdir(previous)
    write_json(evaluation / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    receipt = evaluate(Path.cwd(), args.run_id, args.plan_sha256)
    print(json.dumps({"run_id": args.run_id, "disposition": receipt["disposition"]}))
    if not receipt["disposition"].startswith("SCORED_"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
