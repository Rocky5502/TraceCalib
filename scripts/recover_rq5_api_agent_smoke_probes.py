from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from run_rq5_api_mini_single import (
    ApiLedger,
    _load_instance,
    _load_secret,
    _run_probe,
)

from tracecalib.features import CHECKPOINTS
from tracecalib.instrumentation.confidence import confidence_prompt
from tracecalib.instrumentation.schema import Stage, TraceEvent
from tracecalib.instrumentation.store import AppendOnlyJsonlStore


def _load_events(path: Path) -> list[TraceEvent]:
    return [
        TraceEvent.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _amendment(frozen: dict[str, Any], family: str) -> dict[str, Any]:
    matches = [
        item
        for item in frozen["agent_smoke"].get("compatibility_amendments", [])
        if item.get("id") == "RQ5-API-AGENT-SMOKE-AMENDMENT-03"
        and item.get("family") == family
    ]
    if len(matches) != 1 or matches[0].get("action") != "rerun_missing_confidence_probes_only":
        raise SystemExit("Frozen probe-recovery amendment is absent or invalid")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recover only frozen missing RQ5 agent-smoke probes"
    )
    parser.add_argument("--family", choices=["deepseek"], default="deepseek")
    parser.add_argument(
        "--freeze",
        type=Path,
        default=Path("artifacts/frozen/rq5_api_execution_protocol.json"),
    )
    parser.add_argument(
        "--pricing", type=Path, default=Path("configs/api_pricing_snapshot.yaml")
    )
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("artifacts/analysis/rq5_api/api_cost_ledger.csv"),
    )
    parser.add_argument(
        "--source-root", type=Path, default=Path("artifacts/private/rq5_api/agent_smoke")
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/private/rq5_api/agent_smoke_probe_recovery"),
    )
    args = parser.parse_args()

    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    amendment = _amendment(frozen, args.family)
    instance_id = frozen["agent_smoke"]["instance_id"]
    parent_run_id = f"rq5-api-smoke-{args.family}-{instance_id}"
    run_id = f"{parent_run_id}-compat03"
    source_dir = args.source_root / parent_run_id
    source_record = json.loads((source_dir / "run_record.json").read_text(encoding="utf-8"))
    if source_record.get("status") != "invalid_trace":
        raise SystemExit("Probe recovery requires the preserved invalid-trace parent")
    events = _load_events(source_dir / "normalized_trace.jsonl")
    if not events:
        raise SystemExit("Parent trace is empty")
    if any(event.event_type == "uncertainty_probe" for event in events):
        raise SystemExit("Parent trace already contains confidence probes")

    output_dir = args.output_root / run_id
    record_path = output_dir / "recovery_record.json"
    if record_path.exists():
        raise SystemExit("Recovery record already exists; refusing duplicate calls")
    output_dir.mkdir(parents=True, exist_ok=True)
    instance = _load_instance(args.dataset, instance_id)
    exact_model = frozen["models"][args.family]
    pricing = yaml.safe_load(args.pricing.read_text(encoding="utf-8"))
    key = _load_secret(args.key_file)
    ledger = ApiLedger(
        path=args.ledger,
        run_id=run_id,
        protocol_id=frozen["protocol_id"],
        family=args.family,
        model=exact_model,
        task_id=instance_id,
        condition="clean",
        pricing=pricing,
        global_ceiling_cny=float(frozen["budget"]["hard_ceiling_cny"]),
        smoke_ceiling_cny=float(frozen["agent_smoke"]["hard_ceiling_cny"]),
    )
    started = datetime.now(UTC)
    probes: list[dict[str, Any]] = []
    recovered_events: list[TraceEvent] = list(events)
    for index, checkpoint in enumerate(CHECKPOINTS):
        value, input_tokens, output_tokens, response_hash = _run_probe(
            base_url=frozen["gateway"]["base_url"],
            key=key,
            model=exact_model,
            messages=confidence_prompt(str(instance["problem_statement"]), events, checkpoint),
            ledger=ledger,
            private_path=output_dir / f"probe_{index + 1}.json",
            max_tokens=int(amendment["probe_max_tokens"]),
            phase="agent_smoke_probe_recovery",
        )
        probes.append(
            {
                "checkpoint": checkpoint,
                "verbal_confidence": value,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "response_sha256": response_hash,
            }
        )
        reference = events[0]
        recovered_events.append(
            TraceEvent(
                run_id=parent_run_id,
                step_id=max(event.step_id for event in events) + index + 1,
                progress=checkpoint,
                stage=Stage.OTHER,
                event_type="uncertainty_probe",
                agent_id=reference.agent_id,
                model_id=reference.model_id,
                provider=reference.provider,
                task_id=reference.task_id,
                repository=reference.repository,
                seed=reference.seed,
                model_response_ref=f"sha256:{response_hash}",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                uncertainty={"verbal_confidence": value},
                metadata={
                    "measurement_only": True,
                    "probe_contract": "standardized_prefix_confidence_v1",
                    "compatibility_amendment": amendment["id"],
                    "logprobs": "LOGPROBS_UNAVAILABLE",
                },
            )
        )

    recovered_trace = output_dir / "normalized_trace.recovered.jsonl"
    store = AppendOnlyJsonlStore(recovered_trace)
    for event in recovered_events:
        store.append_event(event)
    rows = [row for row in ledger.rows if row.get("run_id") == run_id]
    record = {
        "schema_version": 1,
        "protocol_id": frozen["protocol_id"],
        "amendment_id": amendment["id"],
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "family": args.family,
        "model_id": exact_model,
        "status": "VALID",
        "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "probe_count": len(probes),
        "required_probe_count": len(CHECKPOINTS),
        "probe_max_tokens": int(amendment["probe_max_tokens"]),
        "probes": probes,
        "api_call_count": len(rows),
        "estimated_cost_cny": round(
            sum(float(row.get("estimated_charge_cny") or 0) for row in rows), 6
        ),
        "source_trace": (source_dir / "normalized_trace.jsonl").as_posix(),
        "recovered_trace": recovered_trace.as_posix(),
        "scientific_behavior_changed": False,
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
