"""Freeze and score the authorized first Llama Mini-SWE-only robustness tranche."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from scripts import run_scientific_pilot as runtime
from scripts.audit_rq5_llama_transport_smoke import audit_run
from scripts.run_rq3_action_admission_gate import now
from scripts.run_rq3_pro_v2_live_pair import write_json
from tracecalib.config import load_yaml

CANDIDATE = Path("artifacts/protocol_amendments/rq5-llama31-mini-swe-restricted-v2.candidate.json")
FROZEN = Path("artifacts/protocol_amendments/rq5-llama31-mini-bounded-v1.json")
CONDITIONS = Path("artifacts/study_condition_manifest.json")
HARNESS = Path("data/cache/full_study_harness_dataset.json")
RAW_CACHE = Path("data/cache/swebench_raw_file_cache.json")
OFFLINE_ADAPTER = Path("compat/swebench_offline")
MODEL_PATH = Path("artifacts/private/models/llama31")
DEPLOYMENT = Path("artifacts/analysis/rq5_local/llama31_deployment_smoke.json")
MODEL_KEY = "llama_3_1_8b_instruct"
DISTRO = "Ubuntu-24.04"
PORT = 8001
RUNS = Path("artifacts/private/rq5_llama_mini/tranche01")
AUDIT = Path("artifacts/audits/rq5_llama_mini_tranche01.json")
IMAGES = (
    "ghcr.io/epoch-research/swe-bench.eval.x86_64.astropy__astropy-13236:latest",
    "swebench/sweb.eval.x86_64.astropy_1776_astropy-13236:latest",
)
INPUTS = (
    CANDIDATE,
    CONDITIONS,
    HARNESS,
    RAW_CACHE,
    DEPLOYMENT,
    Path("artifacts/analysis/rq5_local/llama31_transport_server.json"),
    Path("artifacts/analysis/rq5_local/llama31_agent_transport_smoke.json"),
    Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    Path("configs/models.yaml"),
    Path("configs/agents.yaml"),
    Path("scripts/run_rq5_llama_mini_extension.py"),
    Path("scripts/run_mini_single.py"),
    Path("scripts/run_scientific_pilot.py"),
    Path("scripts/serve_local_openai.py"),
    Path("scripts/record_run_evaluation.py"),
    Path("scripts/audit_rq5_llama_transport_smoke.py"),
    Path("external/mini-swe-agent/src/minisweagent/config/benchmarks/swebench_backticks.yaml"),
    *(OFFLINE_ADAPTER.glob("*.py")),
    *(
        MODEL_PATH / name
        for name in ("config.json", "tokenizer.json", "model.safetensors.index.json")
    ),
)


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def image_ids() -> dict[str, str]:
    ids = subprocess.check_output(
        [
            "wsl.exe",
            "-d",
            DISTRO,
            "--",
            "docker",
            "image",
            "inspect",
            *IMAGES,
            "--format",
            "{{.Id}}",
        ],
        text=True,
        timeout=30,
    ).splitlines()
    if len(ids) != 2 or len(set(ids)) != 1 or not ids[0].startswith("sha256:"):
        raise ValueError("The selected run and evaluation images must match by immutable ID")
    return dict(zip(IMAGES, ids, strict=True))


def freeze() -> str:
    candidate = load(CANDIDATE)
    if any(runtime._sha256(Path(path)) != sha for path, sha in candidate["input_sha256"].items()):
        raise ValueError("Approved Llama candidate lineage changed")
    cells = [c for c in candidate["cells"] if c["cell_id"] in candidate["first_bounded_tranche"]]
    if len(cells) != 3 or {c["instance_id"] for c in cells} != {"astropy__astropy-13236"}:
        raise ValueError("First Llama tranche changed")
    model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
    if any(model[k] != candidate["model"][k] for k in ("model_id", "revision")):
        raise ValueError("Configured Llama identity differs from the approved candidate")
    targets = {c["instance_id"] for c in candidate["cells"]}
    conditions = load(CONDITIONS)
    if conditions["status"] != "HUMAN_VALIDATED_FROZEN":
        raise ValueError("Only human-reviewed condition bytes may be used")
    valid_conditions = {r["instance_id"] for r in conditions["tasks"]}
    if cells[0]["instance_id"] not in valid_conditions:
        raise ValueError("First tranche condition has no approved source")
    checks = {x["instance_id"]: x["base_commit"] for x in load(HARNESS)}
    if any(checks.get(c["instance_id"]) != c["base_commit"] for c in cells):
        raise ValueError("Offline harness task or base SHA drift")
    shards = sorted(MODEL_PATH.glob("model-*-of-*.safetensors"))
    deployment = load(DEPLOYMENT)
    if (
        deployment["status"] != "PASS"
        or deployment["revision"] != model["revision"]
        or len(shards) != 4
    ):
        raise ValueError("Exact previously audited cached Llama snapshot unavailable")
    receipt = {
        "schema_version": 1,
        "status": "FROZEN_AUTHORIZED_BOUNDED",
        "frozen_at_utc": now(),
        "agent": "mini_swe_agent",
        "scientific_role": candidate["scientific_role"],
        "authorization": "Study owner approved the prospective Mini-SWE-only Llama extension.",
        "model_id": model["model_id"],
        "revision": model["revision"],
        "agent_revision": load_yaml("configs/agents.yaml")["agents"]["mini_swe_agent"]["revision"],
        "model_weight_file_sizes": {p.name: p.stat().st_size for p in shards},
        "context_tokens": 32768,
        "completion_tokens": 1024,
        "temperature": 0.0,
        "seed": 20260825,
        "image_ids": image_ids(),
        "cells": cells,
        "full_plan_cells": candidate["planned_cells"],
        "tasks_without_existing_reviewed_condition": sorted(targets - valid_conditions),
        "acceptance": "Each cell has reconstructable checkpoint traces and genuine harness status.",
        "scale_gate": "Three accepted cells, independent of the number resolved.",
        "input_sha256": {p.as_posix(): runtime._sha256(p) for p in INPUTS},
    }
    write_json(FROZEN, receipt)
    return runtime._sha256(FROZEN)


def execute(manifest_hash: str) -> dict:
    if runtime._sha256(FROZEN) != manifest_hash:
        raise ValueError("Exact execution freeze required")
    frozen = load(FROZEN)
    if any(runtime._sha256(Path(p)) != h for p, h in frozen["input_sha256"].items()):
        raise ValueError("Frozen dependency changed")
    if any(
        (MODEL_PATH / p).stat().st_size != n for p, n in frozen["model_weight_file_sizes"].items()
    ):
        raise ValueError("Cached model weights changed")
    if image_ids() != frozen["image_ids"]:
        raise ValueError("Image identity drift")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    RUNS.mkdir(parents=True, exist_ok=False)
    rows = []
    result = {"status": "FAIL", "manifest_sha256": manifest_hash, "rows": rows}
    base_url = f"http://127.0.0.1:{PORT}/v1"
    model_id = frozen["model_id"]
    server_root = RUNS / "server"
    repository = Path.cwd()
    cache = server_root / f"{MODEL_KEY}.requests.jsonl"
    try:
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=repository,
                distribution=DISTRO,
                model_key=MODEL_KEY,
                served_model_name=model_id,
                model_snapshot=runtime._wsl_path(MODEL_PATH),
                port=PORT,
                context_tokens=frozen["context_tokens"],
                stack=stack,
                server_root=server_root,
                record_token_uncertainty=True,
                uncertainty_samples=4,
            )
            try:
                runtime._wait_for_model(base_url, model_id, process, 360)
                provenance = load(server_root / f"{MODEL_KEY}.provenance.json")
                if provenance["revision"] != frozen["revision"]:
                    raise ValueError("Loaded Llama revision differs from the frozen one")
                for spec in frozen["cells"]:
                    cell = runtime.PilotCell(
                        run_id=spec["cell_id"],
                        instance_id=spec["instance_id"],
                        model_key=MODEL_KEY,
                        agent_id="mini_swe_agent",
                        condition=spec["condition"],
                        seed=frozen["seed"],
                    )
                    row = {"run_id": cell.run_id, "condition": cell.condition, "accepted": False}
                    rows.append(row)
                    if image_ids() != frozen["image_ids"]:
                        raise RuntimeError("Cached image changed during the tranche")
                    code = runtime._run_agent(
                        cell,
                        repository=repository,
                        distribution=DISTRO,
                        agent_python=Path(".venv-agents-wsl/bin/python"),
                        base_url=base_url,
                        served_model_name=model_id,
                        condition_manifest=CONDITIONS,
                        output_root=RUNS,
                        request_log=cache,
                        require_uncertainty=True,
                    )
                    row["agent_return_code"] = code
                    run_dir = RUNS / cell.run_id
                    if code or not audit_run(run_dir)["passed"]:
                        raise RuntimeError("Agent returned an invalid or unreconstructable trace")
                    (run_dir / "evaluation").mkdir(exist_ok=True)
                    code, path = runtime._run_evaluation(
                        cell,
                        repository=repository,
                        distribution=DISTRO,
                        harness_python=Path(".venv-harness-wsl/bin/python"),
                        harness_dataset=HARNESS,
                        output_root=RUNS,
                        model_id=model_id,
                        timeout_seconds=1800,
                        offline_cache=RAW_CACHE,
                        offline_adapter=OFFLINE_ADAPTER,
                    )
                    if code or not path.is_file():
                        raise RuntimeError("Offline harness failed to produce a report")
                    subprocess.run(
                        [
                            sys.executable,
                            "scripts/record_run_evaluation.py",
                            str(path),
                            "--run-dir",
                            str(run_dir),
                            "--harness-cache",
                            str(RAW_CACHE),
                        ],
                        stdout=subprocess.DEVNULL,
                        check=True,
                    )
                    summary = load(run_dir / "evaluation/summary.json")
                    if summary["harness_error"] or not (
                        summary["completed"] or summary["empty_patch"]
                    ):
                        raise RuntimeError("Harness did not settle this cell")
                    row.update(
                        resolved=summary["resolved"],
                        accepted=True,
                        report_sha256=summary["harness_report_sha256"],
                        trace=audit_run(run_dir),
                    )
            finally:
                runtime._stop_server(process, pid, DISTRO, MODEL_KEY)
        result["status"] = "PASS" if len(rows) == 3 and all(r["accepted"] for r in rows) else "FAIL"
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["accepted"] = sum(row["accepted"] for row in rows)
    result["resolved"] = sum(bool(row.get("resolved")) for row in rows)
    result["completed_at_utc"] = now()
    write_json(AUDIT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    print(freeze() if args.freeze else execute(args.execute)["status"])
