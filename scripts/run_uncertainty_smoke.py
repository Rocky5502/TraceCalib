from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.config import load_yaml
from tracecalib.instrumentation.schema import TraceEvent
from tracecalib.instrumentation.uncertainty import validate_uncertainty_coverage
from tracecalib.pilot.matrix import PilotCell

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

MODEL_KEYS = ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
AGENTS = ("mini_swe_agent", "agentless")
REQUIRED_KEYS = {
    "verbal_confidence",
    "mean_token_logprob",
    "mean_token_entropy",
    "self_consistency",
    "sample_disagreement",
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _cell(model_key: str, agent: str, instance_id: str, seed: int) -> PilotCell:
    return PilotCell(
        run_id=f"uncertainty-smoke-{model_key}-{agent.replace('_', '-')}",
        instance_id=instance_id,
        agent_id=agent,
        model_key=model_key,
        condition="clean",
        seed=seed,
    )


def _audit_cell(cell: PilotCell, output_root: Path) -> dict[str, Any]:
    run_dir = output_root / cell.run_id
    record = _load(run_dir / "run_record.json")
    events = [
        TraceEvent.model_validate(json.loads(line))
        for line in (run_dir / "normalized_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    observed = {key for event in events for key in event.uncertainty}
    probes = sum(event.event_type == "uncertainty_probe" for event in events)
    attachment = record.get("uncertainty_attachment") or {}
    coverage = validate_uncertainty_coverage(events)
    passed = (
        record.get("status") in {"completed_valid_success", "completed_valid_agent_failure"}
        and REQUIRED_KEYS.issubset(observed)
        and probes == 4
        and int(attachment.get("missing_response_events", -1)) == 0
        and coverage["missing_token_metric_events"] == 0
        and coverage["incomplete_checkpoint_probe_events"] == 0
    )
    return {
        "run_id": cell.run_id,
        "model_key": cell.model_key,
        "agent_id": cell.agent_id,
        "status": record.get("status"),
        "observed_uncertainty_keys": sorted(observed),
        "confidence_probe_events": probes,
        "missing_response_events": attachment.get("missing_response_events"),
        "uncertainty_coverage": coverage,
        "schema_valid_events": len(events),
        "reconstructable": int(attachment.get("missing_response_events", -1)) == 0,
        "passed": passed,
    }


def main() -> None:
    from scripts import run_full_study
    from scripts import run_scientific_pilot as runtime

    parser = argparse.ArgumentParser(
        description="Run the pre-outcome uncertainty instrumentation smoke"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Audit already-preserved cells without starting models or agents",
    )
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--instance-id", default="astropy__astropy-13236")
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--model-key", action="append", choices=MODEL_KEYS)
    parser.add_argument("--agent", action="append", choices=AGENTS)
    parser.add_argument(
        "--output-root", type=Path, default=Path("artifacts/uncertainty_smoke/runs")
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/uncertainty_instrumentation_smoke.json"),
    )
    args = parser.parse_args()

    if args.execute and args.audit_only:
        parser.error("--execute and --audit-only are mutually exclusive")

    model_keys = tuple(args.model_key or MODEL_KEYS)
    agents = tuple(args.agent or AGENTS)
    cells = [
        _cell(model_key, agent, args.instance_id, args.seed)
        for model_key in model_keys
        for agent in agents
    ]
    if not args.execute and not args.audit_only:
        print(f"Plan only: {len(cells)} cells; no model was started.")
        return
    if args.execute:
        repository = Path.cwd().resolve()
        if not run_full_study.repository_is_clean(repository):
            raise SystemExit("Instrumentation smoke refused: repository has uncommitted changes")
        models = load_yaml("configs/models.yaml")["local_models"]
        cache_manifest = _load(Path("artifacts/local_models.json"))
        access_manifest = _load(Path("artifacts/model_access_manifest.json"))
        base_url = f"http://127.0.0.1:{args.port}/v1"
        for model_key in model_keys:
            model_cells = [cell for cell in cells if cell.model_key == model_key]
            pending_cells = [
                cell
                for cell in model_cells
                if not (args.output_root / cell.run_id / "run_record.json").is_file()
            ]
            if not pending_cells:
                continue
            spec = models[model_key]
            served_name = str(spec["model_id"])
            source = run_full_study.resolve_model_source(
                model_key, spec, cache_manifest, access_manifest, runtime._wsl_path
            )
            server_root = (repository / args.output_root).resolve().parent / "servers"
            request_log = server_root / f"{model_key}.requests.jsonl"
            with ExitStack() as stack:
                process, pid_path = runtime._start_server(
                    repository=repository,
                    distribution=args.distribution,
                    model_key=model_key,
                    served_model_name=served_name,
                    model_snapshot=source,
                    port=args.port,
                    context_tokens=args.context_tokens,
                    stack=stack,
                    server_root=server_root,
                    record_token_uncertainty=True,
                    uncertainty_samples=3,
                )
                runtime._wait_for_model(base_url, served_name, process)
                try:
                    for cell in pending_cells:
                        run_dir = args.output_root / cell.run_id
                        if (run_dir / "run_record.json").is_file():
                            continue
                        if run_dir.exists():
                            raise SystemExit(
                                f"Partial smoke cell requires preservation review: {run_dir}"
                            )
                        code = runtime._run_agent(
                            cell,
                            repository=repository,
                            distribution=args.distribution,
                            agent_python=Path(".venv-agents-wsl/bin/python"),
                            base_url=base_url,
                            served_model_name=served_name,
                            condition_manifest=Path("artifacts/study_condition_manifest.json"),
                            output_root=args.output_root,
                            request_log=request_log,
                            require_uncertainty=True,
                        )
                        if code != 0:
                            raise SystemExit(
                                f"Instrumentation smoke cell failed: {cell.run_id}"
                            )
                finally:
                    runtime._stop_server(process, pid_path, args.distribution, model_key)

    rows = [_audit_cell(cell, args.output_root) for cell in cells]
    passing = sum(bool(row["passed"]) for row in rows)
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS" if passing == 6 and len(rows) == 6 else "FAIL",
        "scope": "pre-outcome instrumentation smoke only; not RQ evidence",
        "instance_id": args.instance_id,
        "agents": sorted(set(agents)),
        "model_keys": sorted(set(model_keys)),
        "required_uncertainty_keys": sorted(REQUIRED_KEYS),
        "measurement_scope": {
            "token_metrics": "every_genuine_model_response",
            "sample_metrics": "four_frozen_checkpoint_probes",
            "verbal_confidence": "four_frozen_checkpoint_probes",
        },
        "passing_cells": passing,
        "cells": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
