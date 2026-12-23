from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from tracecalib.config import load_yaml
from tracecalib.pilot import assess_readiness


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate prerequisites and create an auditable pilot execution plan."
    )
    parser.add_argument("--config", default="configs/experiments/pilot.yaml")
    parser.add_argument("--out", default="artifacts/pilot_plan.json")
    parser.add_argument("--readiness-out", default="artifacts/pilot_readiness.json")
    args = parser.parse_args()

    readiness = assess_readiness()
    readiness_path = Path(args.readiness_out)
    readiness_path.parent.mkdir(parents=True, exist_ok=True)
    readiness_path.write_text(
        json.dumps(readiness.as_dict(), indent=2) + "\n", encoding="utf-8"
    )

    config = load_yaml(args.config)
    plan = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "execution_status": "READY_TO_EXECUTE" if readiness.ready else "BLOCKED_NO_GO",
        "pilot_gate": readiness.decision,
        "readiness_manifest": str(readiness_path),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Pilot plan written to {out}")
    print(f"Pilot readiness decision: {readiness.decision}")
    if not readiness.ready:
        blockers = [check.name for check in readiness.checks if check.required and not check.ok]
        raise SystemExit(f"Pilot blocked; unmet required checks: {', '.join(blockers)}")
    print("Prerequisites passed. Execution runner may now consume the frozen pilot plan.")


if __name__ == "__main__":
    main()
