"""Audit or execute one next cell from the bounded SiliconFlow tranche."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from scripts.freeze_rq5_siliconflow_tranche01 import CONDITIONS, checked_bytes
from scripts.prepare_rq5_siliconflow_tranche import (
    BASE,
    BASE_SHA256,
    DATASET,
    PREPARATION,
    agent_contract,
    command_for,
    write_json,
)
from scripts.record_run_evaluation import _io_path
from scripts.rq5_siliconflow_agent_wiring import MANIFEST, STATE
from scripts.rq5_siliconflow_harness_gate import validate_candidate
from scripts.run_rq5_siliconflow_compatibility_smoke import load_env
from scripts.run_rq5_siliconflow_offline_harness import HARNESS_INPUTS, RAW_CACHE, classify
from scripts.run_scientific_pilot import _wsl_path
from tracecalib.instrumentation.schema import RunRecord, RunStatus, TraceEvent

OFFLINE_RECEIPTS = {
    "v1-mini_swe_agent": "6ebc1937fedd564ec2ca9e22290907c55f0780b7026a5b59da74181704ad947b",
    "v1-agentless": "9e9460aa732c4467416823e4a606afea2224337d42f50bac93460cfc96fc38ce",
}
SCORED = {"SCORED_RESOLVED", "SCORED_UNRESOLVED"}


def load_prepared(root: Path, plan_hash: str) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_bytes, manifest_hash = checked_bytes(root / MANIFEST)
    manifest = json.loads(manifest_bytes)
    raw, _ = checked_bytes(root / PREPARATION / "launch_plan.json", plan_hash)
    plan = json.loads(raw)
    if (
        plan["status"] != "PREPARED_DRY_RUN"
        or plan["cell_count"] != 18
        or plan["tranche_sha256"] != manifest_hash
        or plan["outcome_columns_loaded"] is not False
        or [row["run_id"] for row in plan["commands"]]
        != [cell["run_id"] for cell in manifest["cells"]]
        or len({row["run_id"] for row in plan["commands"]}) != 18
    ):
        raise ValueError("Prepared plan is not the complete ordered frozen tranche")
    base = json.loads(checked_bytes(root / BASE, BASE_SHA256)[0])
    for row, cell in zip(plan["commands"], manifest["cells"], strict=True):
        contract_path = PREPARATION / f"{cell['run_id']}.json"
        actual = json.loads(checked_bytes(root / contract_path, row["contract_sha256"])[0])
        if actual != agent_contract(base, cell, manifest, manifest_hash):
            raise ValueError("Cell contract differs from the frozen plan")
        if row["wsl_argv"] != command_for(cell, contract_path):
            raise ValueError("Cell command differs from the prepared adapter binding")
    for name, digest in plan["adapter_source_sha256"].items():
        checked_bytes(root / PREPARATION / "adapters" / name, digest)
    checked_bytes(root / PREPARATION / "trace_pricing.json", plan["trace_pricing_sha256"])
    checked_bytes(root / DATASET, plan["dataset_sha256"])
    checked_bytes(root / CONDITIONS, manifest["frozen_input_sha256"][CONDITIONS.as_posix()])
    task = manifest["cells"][0]["instance_id"]
    checked_bytes(
        root / "data/cache/agentless_structures" / f"{task}.json",
        plan["agentless_structure_sha256"],
    )
    for relpath, digest in HARNESS_INPUTS.items():
        checked_bytes(root / relpath, digest)
    for key, digest in OFFLINE_RECEIPTS.items():
        path = root / STATE / "offline_preflight" / key / "preflight.json"
        receipt = json.loads(checked_bytes(path, digest)[0])
        if receipt["trace_contract_pass"] is not True or receipt["live_calls"] != 0:
            raise ValueError("Offline wrapper preflight did not pass")
    return manifest, plan


def ledger_summary(
    state: Path,
    manifest_hash: str,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    ledger = state / "budget.sqlite"
    if not ledger.is_file():
        return {}, 0
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT digest FROM contract WHERE id = 1").fetchone() != (manifest_hash,):
            raise ValueError("Budget ledger is attached to a different frozen manifest")
        db.row_factory = sqlite3.Row
        attempts: dict[str, list[dict[str, Any]]] = {}
        spent_or_reserved = 0
        for row in db.execute(
            """SELECT run_id, status, model, returned_model,
                      COALESCE(estimated_micros, reserved_micros) AS exposure
               FROM attempts ORDER BY id"""
        ):
            attempts.setdefault(row["run_id"], []).append(dict(row))
            spent_or_reserved += row["exposure"]
    return attempts, spent_or_reserved


def scored_receipt(
    cell: dict[str, Any],
    folder: Path,
    manifest_hash: str,
    plan_hash: str,
    image: str,
    requests: int,
) -> str:
    evaluation = folder / "siliconflow_evaluation"
    receipt = json.loads((evaluation / "receipt.json").read_bytes())
    if any(
        receipt.get(field) != expected
        for field, expected in {
            "run_id": cell["run_id"],
            "instance_id": cell["instance_id"],
            "tranche_sha256": manifest_hash,
            "prepared_plan_sha256": plan_hash,
            "container_network": "none",
            "container_image_id": image,
            "harness_input_sha256": HARNESS_INPUTS,
        }.items()
    ):
        raise ValueError("Evaluation receipt identity or offline inputs drifted")
    status = receipt["disposition"]
    if status not in SCORED:
        return "HARNESS_STOP"
    originals = {}
    for filename, key in (
        ("run_record.json", "input_record_sha256"),
        ("prediction.json", "input_prediction_sha256"),
        ("normalized_trace.jsonl", "input_trace_sha256"),
    ):
        originals[filename] = checked_bytes(folder / filename, receipt[key])[0]
    record = json.loads(originals["run_record.json"])
    RunRecord.model_validate(record)
    trace = [
        TraceEvent.model_validate_json(line)
        for line in originals["normalized_trace.jsonl"].splitlines()
        if line.strip()
    ]
    prediction = json.loads(originals["prediction.json"])
    validate_candidate(cell, record, trace, prediction, requests, 0)
    model_file = cell["model_id"].replace("/", "__")
    report = evaluation / f"{model_file}.{cell['run_id']}.json"
    report_result = json.loads(checked_bytes(report, receipt["report_sha256"])[0])
    empty = not prediction[0]["model_patch"]
    if classify(report_result, cell["instance_id"], empty) != status:
        raise ValueError("Report disagrees with the stored scoring receipt")
    return status


def audit(
    state: Path,
    manifest: dict[str, Any],
    plan: dict[str, Any],
    plan_hash: str,
) -> dict[str, Any]:
    attempts, exposure = ledger_summary(state, plan["tranche_sha256"])
    ids = {cell["run_id"] for cell in manifest["cells"]}
    claims = state / "claims"
    runs = state / "runs"
    unexpected = set(attempts) - ids
    for folder in (claims, runs):
        if folder.is_dir():
            unexpected.update(path.name for path in folder.iterdir() if path.name not in ids)
    if unexpected or exposure < 0 or exposure > manifest["cost_ceiling_cny"] * 1_000_000:
        raise ValueError("Ledger, claim census, or cost exposure differs from the frozen tranche")
    rows = []
    for cell in manifest["cells"]:
        run_id = cell["run_id"]
        folder = _io_path(runs / run_id)
        claim = _io_path(claims / run_id)
        attempt_rows = attempts.get(run_id, [])
        if not claim.exists() and not folder.exists() and not attempt_rows:
            status = "PENDING"
        elif not claim.is_dir() or not (claim / "claim.json").is_file():
            status = "UNRECONCILED_ATTEMPT"
        elif any(row["status"] != "transport_ok" for row in attempt_rows):
            status = (
                "UNRECONCILED_ATTEMPT"
                if any(row["status"] == "reserved" for row in attempt_rows)
                else "PROVIDER_OR_TRANSPORT_STOP"
            )
        elif (folder / "siliconflow_evaluation/receipt.json").is_file():
            try:
                if not attempt_rows or any(
                    row["model"] != cell["model_id"] or row["returned_model"] != cell["model_id"]
                    for row in attempt_rows
                ):
                    raise ValueError("Scored run lacks exact-model provider attempts")
                frozen_claim = json.loads((claim / "claim.json").read_bytes())
                if frozen_claim["run_id"] != run_id or frozen_claim["plan_sha256"] != plan_hash:
                    raise ValueError("Claim belongs to another execution")
                status = scored_receipt(
                    cell,
                    folder,
                    plan["tranche_sha256"],
                    plan_hash,
                    plan["image_id"],
                    len(attempt_rows),
                )
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                status = "INTEGRITY_STOP"
        elif (claim / "stop.json").is_file():
            status = "EXECUTION_STOP"
            if (folder / "run_record.json").is_file():
                record = json.loads((folder / "run_record.json").read_bytes())
                if record.get("status") == RunStatus.PROTOCOL_EXCLUSION:
                    status = "GOVERNED_TECHNICAL_EXCLUSION"
        else:
            status = "UNRECONCILED_ATTEMPT"
        rows.append({"run_id": run_id, "disposition": status, "attempts": len(attempt_rows)})
    counts = Counter(row["disposition"] for row in rows)
    good = counts["SCORED_RESOLVED"] + counts["SCORED_UNRESOLVED"]
    open_cells = counts["PENDING"]
    ordered = all(row["disposition"] in SCORED for row in rows[:good]) and all(
        row["disposition"] == "PENDING" for row in rows[good:]
    )
    if good + open_cells != len(rows) or not ordered:
        disposition = "STOP_AND_PRESERVE"
    elif open_cells:
        disposition = "READY_FOR_NEXT_CELL"
    else:
        disposition = "TRANCHE_CELLS_RECONCILED"
    return {
        "status": disposition,
        "requested": len(rows),
        "scored": good,
        "dispositions": dict(counts),
        "spent_or_reserved_micros_cny": exposure,
        "rows": rows,
    }


def verify_model_catalog(root: Path, manifest: dict[str, Any]) -> None:
    key = os.getenv("SILICONFLOW_API_KEY")
    if not key and (root / ".env.local").is_file():
        key = load_env(root / ".env.local").get("SILICONFLOW_API_KEY")
    if not key:
        raise ValueError("SiliconFlow credential is unavailable")
    try:
        response = httpx.get(
            manifest["provider"]["base_url"] + "/models",
            params={"sub_type": "chat"},
            headers={"Authorization": f"Bearer {key}"},
            timeout=15,
            follow_redirects=False,
            trust_env=False,
        )
        response.raise_for_status()
        ids = {item["id"] for item in response.json()["data"]}
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        raise ValueError("SiliconFlow authenticated catalog preflight failed") from None
    if not set(manifest["models"].values()) <= ids:
        raise ValueError("SiliconFlow catalog is missing a frozen model")


def execute_one(root: Path, manifest: dict[str, Any], plan: dict[str, Any], plan_hash: str) -> None:
    state = root / STATE
    counts = audit(state, manifest, plan, plan_hash)
    if counts["status"] != "READY_FOR_NEXT_CELL":
        raise ValueError(counts["status"])
    run_id = next(row["run_id"] for row in counts["rows"] if row["disposition"] == "PENDING")
    cell = next(row for row in manifest["cells"] if row["run_id"] == run_id)
    image = json.loads((root / "artifacts/images" / f"{cell['instance_id']}.json").read_bytes())
    wsl = ["wsl.exe", "-d", plan["distribution"], "--cd", _wsl_path(root), "--exec"]
    observed = subprocess.run(
        wsl + ["docker", "image", "inspect", image["local_harness_image"], "--format", "{{.Id}}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    ).stdout.strip()
    if observed != image["manifest_digest"] or observed != plan["image_id"]:
        raise ValueError("Cached image identity changed")
    verify_model_catalog(root, manifest)
    claim = _io_path(state / "claims" / run_id)
    # Concurrent invocations select the same first pending cell. Only one can claim it.
    claim.mkdir(parents=True, exist_ok=False)
    write_json(
        claim / "claim.json",
        {
            "run_id": run_id,
            "plan_sha256": plan_hash,
            "claimed_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    entry = next(row for row in plan["commands"] if row["run_id"] == run_id)
    budgeted = ["timeout", "--kill-after=30s", "3600s"]
    with (claim / "trajectory.log").open("xb") as log:
        execution = subprocess.run(
            wsl + budgeted + entry["wsl_argv"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if execution.returncode:
        write_json(claim / "stop.json", {"phase": "trajectory", "code": execution.returncode})
        return
    raw_cache = _wsl_path(root / RAW_CACHE)
    with (claim / "evaluation.log").open("xb") as log:
        evaluation = subprocess.run(
            wsl
            + budgeted
            + [
                "env",
                "PYTHONPATH=compat/swebench_offline:src:.",
                f"TRACECALIB_SWEBENCH_RAW_CACHE={raw_cache}",
                ".venv-harness-wsl/bin/python",
                "-m",
                "scripts.run_rq5_siliconflow_offline_harness",
                run_id,
                "--plan-sha256",
                plan_hash,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if evaluation.returncode:
        write_json(claim / "stop.json", {"phase": "evaluation", "code": evaluation.returncode})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--execute-one", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    manifest, plan = load_prepared(root, args.plan_sha256)
    if args.execute_one:
        execute_one(root, manifest, plan, args.plan_sha256)
    result = audit(root / STATE, manifest, plan, args.plan_sha256)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}))
    if result["status"] == "STOP_AND_PRESERVE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
