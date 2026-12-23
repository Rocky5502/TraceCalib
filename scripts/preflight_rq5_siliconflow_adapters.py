"""Exercise the two private launch commands in WSL with a non-billable local fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

from scripts import rq5_siliconflow_agent_wiring as wiring
from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes
from scripts.prepare_rq5_siliconflow_tranche import PREPARATION
from scripts.rq5_siliconflow_harness_gate import validate_candidate
from scripts.rq5_siliconflow_transport import ENDPOINT, SiliconFlowTransport
from tracecalib.instrumentation.schema import RunRecord, TraceEvent


def reply(request: httpx.Request, agent: str, model: str) -> httpx.Response:
    if str(request.url) != ENDPOINT:
        raise AssertionError("The fixture received an unexpected endpoint")
    body = json.loads(request.content)
    if body["model"] != model or body["max_tokens"] != 1024 or body["stream"] is not False:
        raise AssertionError("The fixture received non-frozen request settings")
    is_probe = any(
        "Estimate whether the coding agent will ultimately produce a patch" in msg["content"]
        for msg in body["messages"]
    )
    if is_probe:
        content = '{"confidence_success": 0.5}'
    elif agent == "mini_swe_agent":
        content = " ```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"
    else:
        # The intent is to validate the normalizer and accounting of an empty localization.
        content = "No file selected in this offline fixture."
    return httpx.Response(
        200,
        json={
            "id": "offline-fixture",
            "model": model,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        },
    )


def run(agent: str, directory: Path, plan_sha256: str) -> dict[str, Any]:
    root = Path.cwd()
    raw, manifest_sha = checked_bytes(wiring.MANIFEST)
    manifest = json.loads(raw)
    cell = next(
        row
        for row in manifest["cells"]
        if row["agent"] == agent and row["family"] == "deepseek" and row["condition"] == "clean"
    )
    run_id = cell["run_id"]
    plan_raw, _ = checked_bytes(PREPARATION / "launch_plan.json", plan_sha256)
    plan = json.loads(plan_raw)
    if plan["tranche_sha256"] != manifest_sha:
        raise ValueError("Prepared plan does not match the frozen manifest")
    planned = next(row for row in plan["commands"] if row["run_id"] == run_id)
    argv = list(planned["wsl_argv"][4:])
    runner = Path(argv[0])
    checked_bytes(runner, plan["adapter_source_sha256"][runner.name])
    if "--core-runner" in argv:
        core = Path(argv[argv.index("--core-runner") + 1])
        checked_bytes(core, plan["adapter_source_sha256"][core.name])
    checked_bytes(Path(argv[argv.index("--freeze") + 1]), planned["contract_sha256"])
    checked_bytes(Path(argv[argv.index("--pricing") + 1]), plan["trace_pricing_sha256"])
    directory.mkdir(parents=True, exist_ok=False)
    for option, target in (
        ("--output-root", directory / "runs"),
        ("--ledger", directory / "calls.csv"),
    ):
        argv[argv.index(option) + 1] = str(target)
    budget = directory / "budget.sqlite"
    model = cell["model_id"]

    with httpx.Client(transport=httpx.MockTransport(lambda req: reply(req, agent, model))) as http:
        transport = SiliconFlowTransport(root, wiring.MANIFEST, budget, "offline-fixture-key", http)

        def fixture_bind(
            contract: dict[str, Any],
            cell_run: str,
            task: str,
            condition: str,
            called_agent: str,
            called_model: str,
        ) -> wiring.AgentTransport:
            if contract["siliconflow_tranche_sha256"] != manifest_sha:
                raise ValueError("Offline execution contract differs from the frozen plan")
            if cell_run != run_id:
                raise ValueError("Offline execution started a different cell")
            wiring.validate_cell(manifest, cell_run, task, condition, called_agent, called_model)
            return wiring.AgentTransport(transport, run_id, model)

        try:
            with (
                patch.object(wiring, "bind_transport", fixture_bind),
                patch.object(sys, "argv", argv),
                patch.object(sys, "path", [str(runner.parent), *sys.path]),
            ):
                runpy.run_path(str(runner), run_name="__main__")
            return_code = 0
        except SystemExit as exc:
            return_code = int(exc.code) if isinstance(exc.code, int) else 1

    run_dir = directory / "runs" / run_id
    record_path = run_dir / "run_record.json"
    result: dict[str, Any] = {
        "scope": "OFFLINE_SYNTHETIC_FIXTURE",
        "agent": agent,
        "return_code": return_code,
        "live_calls": 0,
        "study_cells_executed": 0,
        "trace_contract_pass": False,
    }
    with closing(sqlite3.connect(budget)) as db:
        counts = dict(
            db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status").fetchall()
        )
    result["fixture_calls"] = sum(counts.values())
    if record_path.is_file():
        record = json.loads(record_path.read_bytes())
        result["record_status"] = record.get("status")
        trace = [
            TraceEvent.model_validate_json(line)
            for line in (run_dir / "normalized_trace.jsonl").read_bytes().splitlines()
            if line.strip()
        ]
        result["checkpoint_events"] = sum(
            event.event_type == "uncertainty_probe" for event in trace
        )
        try:
            RunRecord.model_validate(record)
            validate_candidate(
                cell,
                record,
                trace,
                json.loads((run_dir / "prediction.json").read_bytes()),
                counts.get("transport_ok", 0),
                sum(counts.values()) - counts.get("transport_ok", 0),
            )
        except ValueError:
            pass
        else:
            result["trace_contract_pass"] = True
        result["native_record_sha256"] = hashlib.sha256(record_path.read_bytes()).hexdigest()
    (directory / "preflight.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("mini_swe_agent", "agentless"), required=True)
    parser.add_argument("--label", required=True, choices=("v1", "v2", "v3"))
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    directory = wiring.STATE / "offline_preflight" / f"{args.label}-{args.agent}"
    result = run(args.agent, directory, args.plan_sha256)
    print(json.dumps(result))
    if not result["trace_contract_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
