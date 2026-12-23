"""Run and audit the authorized CloudRouter tranche one verified cell at a time."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from scripts import check_rq5_cloudrouter_live as live_check
from scripts import rq5_cloudrouter_agent_wiring as wiring
from scripts.derive_rq5_cloudrouter_runners import AGENTLESS, CORE, MINI
from scripts.prepare_rq5_cloudrouter_tranche import PARENT, PREPARATION, read, write_new
from scripts.rq5_cloudrouter_budget import BudgetStop
from scripts.rq5_cloudrouter_wire import ROUTES
from scripts.run_rq5_siliconflow_offline_harness import (
    HARNESS_DATASET,
    RAW_CACHE,
    classify,
    produce_report,
)
from scripts.secret_scan_repository import repository_candidates, scan_paths
from tracecalib.instrumentation.schema import RunRecord, RunStatus, TraceEvent

ACCEPTED = {"SCORED_RESOLVED", "SCORED_UNRESOLVED"}
RUNS = wiring.STATE / "runs"
CLAIMS = wiring.STATE / "claims"
LEDGER = wiring.STATE / "cost_guard.sqlite"
AGENT_LEDGER = wiring.STATE / "agent_calls.csv"
SUMMARY = wiring.STATE / "tranche_completion.json"


def cell_argv(cell: dict) -> list[str]:
    runners = PREPARATION / "derived"
    task, family = cell["instance_id"], cell["family"]
    if cell["agent"] == "mini_swe_agent":
        args = [(runners / MINI).as_posix(), task, family]
    elif cell["agent"] == "agentless":
        args = [(runners / AGENTLESS).as_posix(), family, "--instance-id", task,
                "--core-runner", (runners / CORE).as_posix()]
    else:
        raise BudgetStop("Prepared runner is outside the two-agent roster")
    return args + ["--run-id", cell["run_id"], "--condition", cell["condition"]]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_preparation(selection: dict, authorization: dict, plan_sha: str) -> tuple[dict, dict]:
    plan, sha = read(PREPARATION / "dry_plan.json")
    contract, contract_sha = read(PREPARATION / "dry_contract.json")
    if (
        sha != plan_sha or authorization.get("prepared_plan_sha256") != sha
        or plan["status"] != "DRY_PLAN_ONLY"
        or plan["selection_sha256"] != authorization["selection_sha256"]
        or plan["dry_contract_sha256"] != contract_sha
        or contract.get("cloudrouter_launch_sha256") is not None
        or [c["run_id"] for c in plan["cells"]] != [c["run_id"] for c in selection["cells"]]
        or len(plan["cells"]) != 24
    ):
        raise BudgetStop("Prepared plan or contract does not match the live tranche")
    inputs = plan["input_sha256"] | {
        str(PREPARATION / "derived" / p): h for p, h in plan["runner_sha256"].items()
    }
    if any(digest(Path(p)) != h for p, h in inputs.items()):
        raise BudgetStop("A prepared runner or evaluation input changed")
    if any([arg.replace("\\", "/") for arg in recorded["agent_argv_head"]] != cell_argv(cell)
           for recorded, cell in zip(plan["cells"], selection["cells"], strict=True)):
        raise BudgetStop("Recorded commands do not match the manifest-derived runner arguments")
    return plan, contract


def validated_artifacts(cell: dict, state: Path | None = None) -> dict:
    run_id = cell["run_id"]
    folder = (RUNS if state is None else state / "runs") / run_id
    provider_ledger = LEDGER if state is None else state / "cost_guard.sqlite"
    agent_ledger = AGENT_LEDGER if state is None else state / "agent_calls.csv"
    record, record_hash = read(folder / "run_record.json")
    RunRecord.model_validate(record)
    parent, _ = read(PARENT)
    (task,) = [row for row in parent["tasks"] if row["instance_id"] == cell["instance_id"]]
    expected = {
        "run_id": run_id, "task_id": cell["instance_id"], "agent_id": cell["agent"],
        "model_id": cell["model_id"], "condition": cell["condition"],
        "repository": task["repo"], "repository_commit": task["base_commit"],
        "runner_scope": "rq5_cloudrouter", "provider": f"cloudrouter/{cell['family']}",
    }
    if (
        any(record.get(k) != v for k, v in expected.items())
        or record.get("status") != RunStatus.COMPLETED_VALID_AGENT_FAILURE
        or record.get("resolved") is not None or record.get("infrastructure_reason")
        or record.get("private_secret_scan_pass") is not True
        or record.get("test_outcomes_read") is not False
    ):
        raise BudgetStop("Only complete provider-valid, unevaluated trajectories can be scored")
    with closing(sqlite3.connect(provider_ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        calls = db.execute(
            "SELECT status, model, input_tokens, output_tokens, provider_id "
            "FROM attempts WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall()
    if len(calls) != record.get("api_call_count") or len(calls) <= 4 or any(
        status != "verified" or model != cell["model_id"]
        or inputs is None or outputs is None or not provider_id
        for status, model, inputs, outputs, provider_id in calls
    ):
        raise BudgetStop("Provider and agent attempt accounting disagree")
    with agent_ledger.open(newline="", encoding="utf-8") as stream:
        agent_calls = [
            (row["returned_model"], row["input_tokens"], row["output_tokens"], row["request_id"])
            for row in csv.DictReader(stream) if row["run_id"] == run_id
        ]
    if agent_calls != [(m, str(i), str(o), rid) for _, m, i, o, rid in calls]:
        raise BudgetStop("Agent ledger identity or tokens differ from the attempt ledger")
    trace_path = folder / "normalized_trace.jsonl"
    events = [TraceEvent.model_validate_json(line)
              for line in trace_path.read_bytes().splitlines() if line.strip()]
    probes = [e.progress for e in events if e.event_type == "uncertainty_probe"
              and "verbal_confidence" in e.uncertainty]
    if (
        sorted(probes) != [0.25, 0.5, 0.75, 1.0]
        or not any(e.event_type != "uncertainty_probe" and e.model_response_ref for e in events)
        or any((e.run_id, e.agent_id, e.model_id, e.task_id) != (
            run_id, cell["agent"], cell["model_id"], cell["instance_id"],
        ) for e in events)
    ):
        raise BudgetStop("Trace identities or uncertainty checkpoints are incomplete")
    prediction, prediction_hash = read(folder / "prediction.json")
    if (
        len(prediction) != 1 or prediction[0].get("instance_id") != cell["instance_id"]
        or prediction[0].get("model_name_or_path") != cell["model_id"]
        or not isinstance(prediction[0].get("model_patch"), str)
    ):
        raise BudgetStop("Prediction does not match the frozen cell")
    return {
        "record_sha256": record_hash, "trace_sha256": digest(trace_path),
        "prediction_sha256": prediction_hash, "verified_provider_calls": len(calls),
        "empty_patch": not prediction[0]["model_patch"],
    }


def score(cell: dict, plan: dict, auth_sha: str, state: Path | None = None) -> None:
    repo = Path.cwd()
    if os.environ.get("TRACECALIB_SWEBENCH_RAW_CACHE") != str(repo / RAW_CACHE):
        raise BudgetStop("Scoring requires the pinned offline evaluator and cache")
    run_id = cell["run_id"]
    inputs = validated_artifacts(cell, state)
    folder = ((RUNS if state is None else state / "runs") / run_id).resolve()
    evaluation = folder / "offline_evaluation"
    evaluation.mkdir(exist_ok=False)
    try:
        produce_report(
            image=plan["verifier_image"], image_id=plan["verifier_image_id"],
            dataset=repo / HARNESS_DATASET, prediction=folder / "prediction.json",
            instance_id=cell["instance_id"], run_id=run_id, evaluation=evaluation,
        )
    finally:
        os.chdir(repo)
    report, report_sha = read(evaluation / f"{cell['model_id']}.{run_id}.json")
    result = classify(report, cell["instance_id"], inputs["empty_patch"])
    write_new(evaluation / "receipt.json", inputs | {
        "run_id": run_id, "authorization_sha256": auth_sha, "report_sha256": report_sha,
        "verifier_image_id": plan["verifier_image_id"], "disposition": result,
    })
    if result not in ACCEPTED:
        raise BudgetStop("Offline harness did not produce a scored outcome")


def verify_receipt(cell: dict, plan: dict, auth_sha: str, state: Path | None = None) -> str:
    run_id = cell["run_id"]
    folder = (RUNS if state is None else state / "runs") / run_id / "offline_evaluation"
    receipt, _ = read(folder / "receipt.json")
    report, report_sha = read(folder / f"{cell['model_id']}.{run_id}.json")
    expected = validated_artifacts(cell, state) | {
        "run_id": run_id, "authorization_sha256": auth_sha, "report_sha256": report_sha,
        "verifier_image_id": plan["verifier_image_id"],
    }
    result = classify(report, cell["instance_id"], expected["empty_patch"])
    if result not in ACCEPTED or receipt != expected | {"disposition": result}:
        raise BudgetStop("Scored receipt no longer matches its run and offline report")
    return result


def run(selection: dict, authorization: dict, auth_sha: str, plan_sha: str) -> dict:
    if sys.platform != "linux":
        raise BudgetStop("Launch this tranche from the pinned WSL agent environment")
    plan, dry_contract = verify_preparation(selection, authorization, plan_sha)
    harness_python = Path(".venv-harness-wsl/bin/python")
    if not harness_python.is_file():
        raise BudgetStop("Pinned offline evaluator Python is unavailable")
    if not scan_paths(Path.cwd(), repository_candidates(Path.cwd()))["passed"]:
        raise BudgetStop("The repository secret scan did not pass")
    if not wiring.LIVE_CHECK.exists():
        live_check.run(plan_sha)
    wiring.verify_live_check(auth_sha)
    transport_receipt, _ = read(wiring.LIVE_CHECK)
    budget = wiring.open_budget(selection, authorization, auth_sha)
    RUNS.mkdir(parents=True, exist_ok=True)
    CLAIMS.mkdir(parents=True, exist_ok=True)
    known = {c["run_id"] for c in selection["cells"]}
    if {p.stem for p in CLAIMS.glob("*.json")} - known or {p.name for p in RUNS.iterdir()} - known:
        raise BudgetStop("Run state includes an unregistered cell")
    counts: Counter = Counter()
    for cell in selection["cells"]:
        run_id = cell["run_id"]
        claim = CLAIMS / f"{run_id}.json"
        folder = RUNS / run_id
        receipt = folder / "offline_evaluation/receipt.json"
        if receipt.is_file():
            prior, _ = read(claim)
            if prior.get("authorization_sha256") != auth_sha or prior.get("run_id") != run_id:
                raise BudgetStop("Recorded result is missing its matching run claim")
            counts[verify_receipt(cell, plan, auth_sha)] += 1
            continue
        if claim.exists() or folder.exists():
            raise BudgetStop("An earlier cell needs reconciliation before any new attempt")
        write_new(claim, {"run_id": run_id, "authorization_sha256": auth_sha,
                          "started_at_utc": datetime.now(UTC).isoformat()})
        folder.mkdir(exist_ok=False)
        contract = folder / "execution_contract.json"
        write_new(contract, dry_contract | {
            "cloudrouter_launch_sha256": auth_sha,
            "provider_accessed_at_utc": transport_receipt["finished_at_utc"],
        })
        pricing = folder / "runner_rate_envelope.json"
        write_new(pricing, {
            "usd_to_cny_budget_rate": 7.2,
            "models": {m: {"currency": "CNY", "input_per_million": str(r.input_per_million),
                           "output_per_million": str(r.output_per_million)}
                       for m, r in budget.rates.items()},
        })
        args = cell_argv(cell)
        repo = Path.cwd()
        env = os.environ | {
            "PYTHONPATH": os.pathsep.join((str(repo), str(repo / "src"))),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        }
        with (folder / "agent.log").open("xb") as log:
            completed = subprocess.run(
                [sys.executable, *args, "--freeze", str(contract), "--ledger",
                 str(AGENT_LEDGER), "--pricing", str(pricing),
                 "--output-root", str(RUNS)], env=env, stdout=log, stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode != 0:
            raise BudgetStop("Agent or provider stopped. The raw attempt was preserved.")
        env |= {"PYTHONPATH": "compat/swebench_offline:src",
                "TRACECALIB_SWEBENCH_RAW_CACHE": str(Path(RAW_CACHE).resolve())}
        with (folder / "offline_harness.log").open("xb") as log:
            verifier = subprocess.run(
                [str(harness_python), "-m", "scripts.run_rq5_cloudrouter_tranche",
                 "--score-cell", run_id,
                 "--plan-sha256", plan_sha], env=env, stdout=log, stderr=subprocess.STDOUT,
                check=False,
            )
        if verifier.returncode != 0:
            raise BudgetStop("The offline evaluator stopped. Preserve the cell for audit.")
        disposition = verify_receipt(cell, plan, auth_sha)
        counts[disposition] += 1
        print(json.dumps({"run_id": run_id, "disposition": disposition,
                          "scored": sum(counts.values())}), flush=True)
    with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        calls = db.execute("SELECT run_id, status, upper_microcredits FROM attempts").fetchall()
    expected_ids = known | {f"cloudrouter-live-check-{model}" for model in ROUTES}
    if (
        {row[0] for row in calls} != expected_ids
        or any(row[1] != "verified" or row[2] is None for row in calls)
    ):
        raise BudgetStop("Final attempt ledger includes an incomplete or unregistered route")
    upper = budget.prior + sum(row[2] for row in calls)
    if upper > budget.cap:
        raise BudgetStop("Final attempt ledger exceeds the frozen cap")
    result = {
        "status": "PASS", "scored": sum(counts.values()), "dispositions": dict(counts),
        "authorization_sha256": auth_sha, "dry_plan_sha256": plan_sha,
        "charge_upper_bound_microcredits_including_prior_usage": upper,
    }
    if SUMMARY.is_file():
        stored, _ = read(SUMMARY)
        if stored != result:
            raise BudgetStop("Replayed study audit differs from the stored final audit")
    else:
        write_new(SUMMARY, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--score-cell")
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    if not args.execute and not args.score_cell:
        selection, _ = read(wiring.SELECTION)
        claims = list(CLAIMS.glob("*.json"))
        print(json.dumps({"planned": selection["cell_count"], "claimed": len(claims),
                          "authorization_present": wiring.AUTHORIZATION.is_file(),
                          "live_check_present": wiring.LIVE_CHECK.is_file()}))
        return
    try:
        selection, authorization, auth_sha = wiring.load_authorized_scope()
        if args.execute:
            print(json.dumps(run(selection, authorization, auth_sha, args.plan_sha256)))
        else:
            plan, _ = verify_preparation(selection, authorization, args.plan_sha256)
            wiring.verify_live_check(auth_sha)
            (cell,) = [row for row in selection["cells"] if row["run_id"] == args.score_cell]
            claim, _ = read(CLAIMS / f"{cell['run_id']}.json")
            if claim.get("authorization_sha256") != auth_sha or claim["run_id"] != cell["run_id"]:
                raise BudgetStop("Scoring requires the matching study claim")
            score(cell, plan, auth_sha)
    except BudgetStop as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
