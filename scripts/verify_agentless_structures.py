from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify prepared Agentless structures")
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/pilot_task_manifest.json"))
    parser.add_argument("--structures", type=Path, default=Path("data/cache/agentless_structures"))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/agentless_structure_inventory.json")
    )
    args = parser.parse_args()

    tasks = _load(args.tasks)["tasks"]
    rows: list[dict[str, Any]] = []
    for index, task in enumerate(tasks, start=1):
        instance_id = str(task["instance_id"])
        path = args.structures / f"{instance_id}.json"
        if not path.is_file():
            rows.append({"instance_id": instance_id, "passed": False, "reason": "missing"})
            continue
        structure = _load(path)
        source_image = (
            "swebench/sweb.eval.x86_64." + instance_id.replace("__", "_1776_") + ":latest"
        )
        structure_value = structure.get("structure")
        passed = (
            structure.get("instance_id") == instance_id
            and structure.get("repo") == task["repo"]
            and structure.get("base_commit") == task["base_commit"]
            and structure.get("source_image") == source_image
            and isinstance(structure_value, (dict, list))
            and bool(structure_value)
        )
        rows.append(
            {
                "instance_id": instance_id,
                "structure_bytes": path.stat().st_size,
                "top_level_entries": (
                    len(structure_value) if isinstance(structure_value, (dict, list)) else 0
                ),
                "base_commit": structure.get("base_commit"),
                "source_image": structure.get("source_image"),
                "passed": passed,
            }
        )
        print(f"[{index}/{len(tasks)}] {instance_id}: {'PASS' if passed else 'FAIL'}")

    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "task_count": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.out)
    if payload["passed"] != len(rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
