from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.instrumentation.schema import RunRecord
from tracecalib.instrumentation.store import AppendOnlyJsonlStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize a native mini-SWE-agent trajectory")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-name", default="normalized_trace.v2.jsonl")
    args = parser.parse_args()
    trajectory_path = args.run_dir / "native_trajectory.json"
    run_record_path = args.run_dir / "run_record.json"
    output_path = args.run_dir / args.out_name
    if output_path.exists():
        raise SystemExit(f"Refusing to overwrite append-only trace: {output_path}")

    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    raw_record = json.loads(run_record_path.read_text(encoding="utf-8"))
    record = RunRecord.model_validate(raw_record)
    context = AdapterContext(
        run_id=record.run_id,
        task_id=record.task_id,
        repository=record.repository,
        agent_id=record.agent_id,
        model_id=record.model_id,
        provider=record.provider,
        seed=record.seed,
    )
    events = MiniSweAgentAdapter(context).normalize_messages(trajectory["messages"])
    store = AppendOnlyJsonlStore(output_path)
    for event in events:
        store.append_event(event)
    raw_record["trace_path"] = str(output_path)
    raw_record["normalized_event_count"] = len(events)
    run_record_path.write_text(json.dumps(raw_record, indent=2) + "\n", encoding="utf-8")
    print(f"normalized_events={len(events)}")
    print(f"trace_path={output_path}")


if __name__ == "__main__":
    main()
