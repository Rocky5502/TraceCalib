from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the four-cell frozen RQ5 API agent smoke")
    parser.add_argument(
        "--freeze", type=Path, default=Path("artifacts/frozen/rq5_api_execution_protocol.json")
    )
    parser.add_argument(
        "--events", type=Path, default=Path("artifacts/private/rq5_api/agent_smoke_events.jsonl")
    )
    args = parser.parse_args()
    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    scope = frozen["agent_smoke"]
    args.events.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for family in frozen["models"]:
        run_id = f"rq5-api-smoke-{family}-{scope['instance_id']}"
        run_record = Path("artifacts/private/rq5_api/agent_smoke") / run_id / "run_record.json"
        if run_record.is_file():
            continue
        command = [
            sys.executable,
            "scripts/run_rq5_api_mini_single.py",
            scope["instance_id"],
            family,
            "--run-id",
            run_id,
            "--condition",
            "clean",
            "--freeze",
            str(args.freeze),
        ]
        started = datetime.now(UTC).isoformat()
        completed = subprocess.run(command, check=False)
        event = {
            "captured_at_utc": datetime.now(UTC).isoformat(),
            "started_at_utc": started,
            "event": "agent_smoke_finished",
            "run_id": run_id,
            "family": family,
            "return_code": completed.returncode,
        }
        with args.events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
        if completed.returncode != 0:
            failures.append(run_id)
    if failures:
        raise SystemExit(f"Agent smoke preserved {len(failures)} failed cells")


if __name__ == "__main__":
    main()
