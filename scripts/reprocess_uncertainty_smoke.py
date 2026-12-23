from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.adapters import AdapterContext, AgentlessAdapter
from tracecalib.instrumentation.schema import RunStatus, TraceEvent
from tracecalib.instrumentation.uncertainty import (
    TOKEN_UNCERTAINTY_KEYS,
    attach_response_uncertainty,
    validate_uncertainty_coverage,
)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _events(path: Path) -> list[TraceEvent]:
    return [
        TraceEvent.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _model_key(model_id: str) -> str:
    mapping = {
        "Qwen/Qwen3-8B": "qwen3_8b",
        "mistralai/Mistral-7B-Instruct-v0.3": "mistral_7b_instruct_v03",
        "google/gemma-3-12b-it": "gemma_3_12b_it",
    }
    return mapping[model_id]


def reprocess_run(source: Path, destination: Path, request_log: Path) -> dict[str, Any]:
    record = _json(source / "run_record.json")
    old_events = _events(source / "normalized_trace.jsonl")
    probes = [event for event in old_events if event.metadata.get("measurement_only")]
    probes = [
        event.model_copy(update={"uncertainty": {
            key: value for key, value in event.uncertainty.items() if key == "verbal_confidence"
        }})
        for event in probes
    ]
    if record["agent_id"] == "agentless":
        native = _json(source / "native_trajectory.json")
        context = AdapterContext(
            run_id=record["run_id"],
            task_id=record["task_id"],
            repository=record["repository"],
            agent_id="agentless",
            model_id=record["model_id"],
            provider=record["provider"],
            seed=record["seed"],
        )
        behavior = AgentlessAdapter(context).normalize_pipeline(
            native["localization"], native["repair"]
        )
    else:
        behavior = [
            event.model_copy(update={"uncertainty": {}})
            for event in old_events
            if not event.metadata.get("measurement_only")
        ]
    events, attachment = attach_response_uncertainty(
        behavior + probes,
        request_log,
        datetime.fromisoformat(record["requested_at_utc"]),
    )
    events = [
        event
        if event.metadata.get("measurement_only")
        else event.model_copy(
            update={
                "uncertainty": {
                    key: value
                    for key, value in event.uncertainty.items()
                    if key in TOKEN_UNCERTAINTY_KEYS
                }
            }
        )
        for event in events
    ]
    coverage = validate_uncertainty_coverage(events)
    valid = (
        attachment["missing_response_events"] == 0
        and coverage["missing_token_metric_events"] == 0
        and coverage["checkpoint_probe_events"] == 4
        and coverage["incomplete_checkpoint_probe_events"] == 0
    )
    if not valid:
        raise ValueError(
            f"Reprocessed trace remains invalid: {record['run_id']} "
            f"attachment={attachment} coverage={coverage}"
        )
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite preserved output: {destination}")
    destination.mkdir(parents=True)
    for name in ("native_trajectory.json", "prediction.json"):
        source_file = source / name
        if source_file.is_file():
            shutil.copy2(source_file, destination / name)
    with (destination / "normalized_trace.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for event in events:
            handle.write(event.model_dump_json() + "\n")
    record.update(
        {
            "status": RunStatus.COMPLETED_VALID_AGENT_FAILURE.value,
            "infrastructure_reason": None,
            "trace_path": str(destination / "normalized_trace.jsonl"),
            "normalized_event_count": len(events),
            "uncertainty_attachment": attachment,
            "uncertainty_coverage": coverage,
            "reprocessed_at_utc": datetime.now(UTC).isoformat(),
            "reprocessed_from_preserved_run": str(source),
            "reprocessing_scope": "normalization_and_measurement_attachment_only",
        }
    )
    (destination / "run_record.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "run_id": record["run_id"],
        "attachment": attachment,
        "coverage": coverage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reprocess preserved genuine uncertainty-smoke inference without rerunning it"
    )
    parser.add_argument(
        "--source-root", type=Path, default=Path("artifacts/uncertainty_smoke/runs")
    )
    parser.add_argument(
        "--request-root", type=Path, default=Path("artifacts/uncertainty_smoke/servers")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("artifacts/uncertainty_smoke_v2/runs")
    )
    args = parser.parse_args()
    results = []
    for source in sorted(args.source_root.iterdir()):
        record_path = source / "run_record.json"
        if not record_path.is_file():
            continue
        record = _json(record_path)
        key = _model_key(str(record["model_id"]))
        results.append(
            reprocess_run(
                source,
                args.output_root / source.name,
                args.request_root / f"{key}.requests.jsonl",
            )
        )
    print(json.dumps({"reprocessed_runs": results}, indent=2))


if __name__ == "__main__":
    main()
