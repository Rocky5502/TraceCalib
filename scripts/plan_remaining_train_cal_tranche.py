"""Select a balanced, fresh TRAIN/CAL tranche from the frozen cell matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--replacements", type=Path, required=True)
    parser.add_argument("--prior-plan", type=Path, required=True)
    parser.add_argument("--tranche-id", required=True)
    parser.add_argument("--train-per-combo", type=int, default=11)
    parser.add_argument("--cal-per-combo", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight-out", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        name: (ROOT / value).resolve()
        for name, value in vars(args).items()
        if isinstance(value, Path)
    }
    matrix = load(paths["matrix"])
    tasks = load(paths["tasks"])
    accepted = set(load(paths["accepted"])["run_ids"])
    governed_originals = {
        row["original_run_id"] for row in load(paths["replacements"]).get("relationships", [])
    }
    partition = {row["instance_id"]: row["partition"] for row in tasks["tasks"]}
    eligible = []
    for cell in matrix["cells"]:
        run_id = cell["run_id"]
        part = partition.get(cell["instance_id"])
        if part not in {"train", "calibration"} or cell["condition"] != "clean":
            continue
        if run_id in accepted or run_id in governed_originals:
            continue
        if (ROOT / "artifacts/runs" / run_id / "run_record.json").exists():
            continue
        eligible.append({**cell, "state": "pending"})

    models = sorted({row["model_key"] for row in matrix["cells"]})
    agents = sorted({row["agent_id"] for row in matrix["cells"]})
    selected: list[dict[str, Any]] = []
    for model in models:
        for agent in agents:
            for part, count in (
                ("train", args.train_per_combo),
                ("calibration", args.cal_per_combo),
            ):
                candidates = sorted(
                    (
                        row
                        for row in eligible
                        if row["model_key"] == model
                        and row["agent_id"] == agent
                        and partition[row["instance_id"]] == part
                    ),
                    key=lambda row: (row["seed"], row["instance_id"], row["run_id"]),
                )
                if len(candidates) < count:
                    raise ValueError(f"Insufficient fresh {part} cells for {model}/{agent}")
                selected.extend(candidates[:count])

    selected.sort(key=lambda row: row["run_id"])
    combo_counts = Counter((row["model_key"], row["agent_id"]) for row in selected)
    partition_counts = Counter(partition[row["instance_id"]] for row in selected)
    run_ids = {row["run_id"] for row in selected}
    checks = {
        "train_cal_only": set(partition_counts) <= {"train", "calibration"},
        "test_cells": sum(partition[row["instance_id"]] == "test" for row in selected),
        "accepted_run_overlap": len(run_ids.intersection(accepted)),
        "governed_original_overlap": len(run_ids.intersection(governed_originals)),
        "existing_terminal_record_overlap": sum(
            (ROOT / "artifacts/runs" / run_id / "run_record.json").exists()
            for run_id in run_ids
        ),
        "duplicate_run_ids": len(selected) - len(run_ids),
        "balanced_model_agent_counts": len(set(combo_counts.values())) == 1,
    }
    passed = all(
        value is True if isinstance(value, bool) else value == 0 for value in checks.values()
    )
    if not passed:
        raise ValueError(f"T08 preflight failed: {checks}")

    prior = load(paths["prior_plan"])
    remaining = [row for row in matrix["cells"] if row["run_id"] not in run_ids]
    ordered_cells = selected + remaining
    if len(ordered_cells) != 1440 or len({row["run_id"] for row in ordered_cells}) != 1440:
        raise ValueError("Output plan must preserve the complete unique 1,440-cell matrix")

    output = {
        **{key: value for key, value in prior.items() if key != "cells"},
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tranche_id": args.tranche_id,
        "status": "READY",
        "cells": ordered_cells,
        "tranche_selection": {
            "kind": f"remaining_clean_train_cal_balanced_{len(selected)}",
            "requested_cells": len(selected),
            "partition_cell_counts": dict(partition_counts),
            "per_model_agent": {
                f"{model}/{agent}": count for (model, agent), count in sorted(combo_counts.items())
            },
            "conditions": ["clean"],
            "test_cells": 0,
            "run_ids": sorted(run_ids),
        },
        "selection_input_hashes": {
            paths[name].relative_to(ROOT).as_posix(): sha256(paths[name])
            for name in ("matrix", "tasks", "accepted", "replacements", "prior_plan")
        },
    }
    preflight = {
        "schema_version": 1,
        "status": "PASS_NOT_LAUNCHED",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tranche_id": args.tranche_id,
        "checks": checks,
        "complete_matrix_cells": len(ordered_cells),
        "selected_cells_are_prefix": [row["run_id"] for row in ordered_cells[: len(selected)]]
        == [row["run_id"] for row in selected],
        "requested_cells": len(selected),
        "partition_cell_counts": dict(partition_counts),
        "model_agent_counts": {
            f"{model}/{agent}": count for (model, agent), count in sorted(combo_counts.items())
        },
        "test_outcomes_opened": False,
        "inference_performed": False,
        "plan_sha256": "PENDING_WRITE",
    }
    paths["out"].parent.mkdir(parents=True, exist_ok=True)
    paths["out"].write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    preflight["plan_sha256"] = sha256(paths["out"])
    paths["preflight_out"].write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": preflight["status"], **output["tranche_selection"]}))


if __name__ == "__main__":
    main()
