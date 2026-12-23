"""Exercise both derived RQ5 runners and the proposed wire adapter using offline replies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import runpy
import sqlite3
import sys
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml

from scripts import rq5_cloudrouter_agent_wiring as wiring
from scripts.audit_rq5_api_main_tranche import audit
from scripts.derive_rq5_cloudrouter_runners import AGENTLESS, CORE, MINI, derive
from scripts.rq5_cloudrouter_budget import CloudRouterBudget, RateCeiling
from scripts.rq5_cloudrouter_wire import ORIGIN, ROUTES
from scripts.run_rq5_siliconflow_offline_harness import (
    HARNESS_DATASET,
    HARNESS_INPUTS,
    RAW_CACHE,
    classify,
    produce_report,
)
from tracecalib.instrumentation.schema import RunRecord, TraceEvent

FROZEN = Path("artifacts/frozen")
ROUTE_EVIDENCE = Path("artifacts/analysis/rq5_api/cloudrouter_prospective_routes.20261214.json")
MODEL = "deepseek-flash"
FAMILY = "deepseek"
PROBE_SOURCE = "Estimate whether the coding agent will ultimately produce a patch"


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(agent: str, out: Path) -> dict:
    routes = read(ROUTE_EVIDENCE)
    for path, expected in routes["input_sha256"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Prospective route evidence changed")
    if routes["origin"] != ORIGIN or any(
        (route["path"], route["key_field"]) != ROUTES[route["exact_model_id"]]
        for route in routes["routes"].values()
    ):
        raise ValueError("Routes differ from the closed adapter inventory")
    smoke = read(FROZEN / "rq5_api_agentless_smoke_protocol.json")
    if smoke["scope"]["partition"] != "train":
        raise ValueError("The offline fixture must use the retained TRAIN smoke task")
    task = smoke["scope"]["instance_id"]
    run_id = f"mock-cloudrouter-{agent}-{task}"
    out.mkdir(parents=True, exist_ok=False)
    runners = out / "derived"
    runner_hashes = derive(Path.cwd(), runners)
    contract = read(FROZEN / "rq5_api_execution_protocol.json")
    contract["main_scope"]["instance_ids"] = [task]
    contract["main_scope"]["conditions"] = ["clean"]
    contract["models"][FAMILY] = MODEL
    contract["protocol_id"] = "rq5-cloudrouter-offline-fixture"
    contract["gateway"]["base_url"] = ORIGIN + "/v1"
    freeze, pricing, ledger = (out / p for p in ("contract.json", "pricing.yaml", "calls.csv"))
    freeze.write_text(json.dumps(contract), encoding="utf-8")
    # These are arithmetic fixture inputs. The live account cost gate uses none of these rates.
    pricing.write_text(yaml.safe_dump({"usd_to_cny_budget_rate": 1, "models": {MODEL: {
        "currency": "CNY", "input_per_million": 1, "output_per_million": 1,
    }}}), encoding="utf-8")
    fixture_key = "offline-fixture-credential"
    root = out / "runs"
    command = [str(runners / MINI), task, FAMILY]
    if agent == "agentless":
        command = [
            str(runners / AGENTLESS), FAMILY, "--instance-id", task,
            "--core-runner", str(runners / CORE),
        ]
    command += [
        "--run-id", run_id, "--condition", "clean", "--freeze", str(freeze),
        "--pricing", str(pricing), "--ledger", str(ledger), "--output-root", str(root),
    ]
    call_ids = []
    attempt_ledger = out / "cost_guard.sqlite"
    budget = CloudRouterBudget(
        attempt_ledger, digest(freeze), Decimal("1"), Decimal("0"),
        {MODEL: RateCeiling(100_000, Decimal("1"), Decimal("1"), Decimal("0"))},
    )

    def fixture(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if (
            str(request.url) != ORIGIN + "/v1/messages"
            or request.headers.get("anthropic-version") != "2023-06-01"
            or request.headers.get("authorization") != f"Bearer {fixture_key}"
            or payload.get("thinking") != {"type": "disabled"}
            or payload.get("temperature") != 0.0
        ):
            raise AssertionError("The runner did not preserve the Messages request contract")
        is_probe = PROBE_SOURCE in payload.get("system", "") or any(
            PROBE_SOURCE in msg["content"] for msg in payload["messages"]
        )
        if payload.get("max_tokens") != (4096 if is_probe else 1024):
            raise AssertionError("The runner changed the primary or confidence-probe cap")
        content = '{"confidence_success": 0.5}' if is_probe else (
            "```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"
            if agent == "mini_swe_agent" else "No file selected in the isolated fixture."
        )
        call_id = f"offline-{agent}-{len(call_ids) + 1}"
        call_ids.append(call_id)
        return httpx.Response(200, json={
            "id": call_id, "model": MODEL, "stop_reason": "end_turn",
            "content": [{"type": "text", "text": content}],
            "usage": {"input_tokens": 8, "output_tokens": 4},
        })

    with httpx.Client(transport=httpx.MockTransport(fixture), trust_env=False) as upstream:
        def fixture_binding(frozen, selected, target, condition, called_agent, model):
            if frozen != contract or (selected, target, condition, called_agent, model) != (
                run_id, task, "clean", agent, MODEL,
            ):
                raise AssertionError("The runner selected a different fixture cell")
            return wiring.AgentTransport(budget, upstream, run_id, MODEL, fixture_key)

        with (
            patch.object(wiring, "bind_transport", fixture_binding),
            patch.object(sys, "argv", command),
            patch.object(sys, "path", [str(runners), *sys.path]),
        ):
            try:
                runpy.run_path(command[0], run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (0, None):
                    print(f"Fixture runner returned {exc.code!s:.300}", file=sys.stderr)

    with ledger.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    run_dir = root / run_id
    record = RunRecord.model_validate(read(run_dir / "run_record.json"))
    events = [TraceEvent.model_validate_json(line) for line in (
        run_dir / "normalized_trace.jsonl"
    ).read_bytes().splitlines() if line.strip()]
    checkpoints = sorted(
        event.progress for event in events
        if event.event_type == "uncertainty_probe" and "verbal_confidence" in event.uncertainty
    )
    cell = {"run_id": run_id, "agent": agent, "condition": "clean", "model_id": MODEL,
            "instance_id": task, "family": FAMILY}
    acceptance = audit(
        {"cells": [cell], "cell_count": 1, "tranche_id": "offline-fixture",
         "protocol_sha256": digest(freeze)}, {}, root, rows, {"passed": True, "finding_count": 0},
    )["rows"][0]
    exact_accounting = (
        record.model_id == MODEL and [row["request_id"] for row in rows] == call_ids
        and len(call_ids) > 4 and all(row["status"] == "VALID" for row in rows)
        and all(row["input_tokens"] == "8" and row["output_tokens"] == "4" for row in rows)
    )
    with closing(sqlite3.connect(attempt_ledger)) as db:
        charges = db.execute("""SELECT provider_id, status, upper_microcredits
                              FROM attempts ORDER BY id""").fetchall()
    cost_guard_passed = charges == [(call_id, "verified", 12) for call_id in call_ids]
    gates = ("trace_reconstructable", "four_checkpoints_present", "black_box_contract_complete",
             "prediction_available", "accounting_complete", "returned_model_identity_valid")
    return {
        "agent": agent, "fixture_task": task, "status": record.status.value,
        "passed": record.status.value == "completed_valid_agent_failure"
        and exact_accounting and cost_guard_passed
        and all(acceptance.get(gate) is True for gate in gates),
        "fixture_calls": len(call_ids), "accounting_passed": exact_accounting,
        "fixture_cost_guard_passed": cost_guard_passed,
        "checkpoints": checkpoints, "derived_runner_sha256": runner_hashes,
        "harness_input_hashes_match": all(digest(Path(p)) == h for p, h in HARNESS_INPUTS.items()),
        "study_cells_executed": 0, "live_calls": 0,
    }


def verify_harness(out: Path) -> dict:
    repo = Path.cwd()
    if os.environ.get("TRACECALIB_SWEBENCH_RAW_CACHE") != str(repo / RAW_CACHE) or any(
        digest(repo / filename) != expected for filename, expected in HARNESS_INPUTS.items()
    ):
        raise ValueError("The offline harness requires the pinned cache and input hashes")
    smoke = read(FROZEN / "rq5_api_agentless_smoke_protocol.json")
    if smoke["scope"]["partition"] != "train":
        raise ValueError("Harness fixture must stay on the pinned TRAIN task")
    task = smoke["scope"]["instance_id"]
    image = read(Path("artifacts/images") / f"{task}.json")
    out.mkdir(parents=True, exist_ok=False)
    prediction = out / "prediction.json"
    model, run_id = "cloudrouter-offline-fixture", "rq5-cloudrouter-harness-check"
    marker = (
        "diff --git a/tracecalib-preflight-marker.txt b/tracecalib-preflight-marker.txt\n"
        "new file mode 100644\n--- /dev/null\n+++ b/tracecalib-preflight-marker.txt\n"
        "@@ -0,0 +1 @@\n+Offline evaluation fixture.\n"
    )
    prediction.write_text(json.dumps([{
        "model_name_or_path": model, "instance_id": task, "model_patch": marker,
    }]), encoding="utf-8")
    try:
        produce_report(
            image=image["local_harness_image"], image_id=image["manifest_digest"],
            dataset=repo / HARNESS_DATASET, prediction=prediction, instance_id=task,
            run_id=run_id, evaluation=out,
        )
    finally:
        os.chdir(repo)
    report = out / f"{model}.{run_id}.json"
    disposition = classify(read(report), task, empty=False)
    return {
        "fixture_task": task, "passed": disposition == "SCORED_UNRESOLVED",
        "fixture_disposition": disposition, "harness_inputs_sha256": HARNESS_INPUTS,
        "harness_report_sha256": digest(report), "image_id": image["manifest_digest"],
        "prediction_sha256": digest(prediction), "container_network": "none",
        "study_cells_executed": 0, "live_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--agent", choices=("mini_swe_agent", "agentless"))
    scope.add_argument("--verify-harness", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.verify_harness:
        result = verify_harness(args.out.resolve())
    else:
        result = run(args.agent, args.out.resolve())
    (args.out / "preflight.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    if not result["passed"] or not result.get("harness_input_hashes_match", True):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
