"""Resume the frozen Llama matrix in non-overlapping, audited three-condition tasks."""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from pathlib import Path

from scripts import run_rq5_llama_mini_extension as runner
from scripts.run_rq3_action_admission_gate import now
from scripts.run_rq3_pro_v2_live_pair import write_json


def paths(batch: int) -> tuple[Path, Path, Path]:
    return (
        Path(f"artifacts/protocol_amendments/rq5-llama31-mini-bounded-v{batch}.json"),
        Path(f"artifacts/audits/rq5_llama_mini_tranche{batch:02d}.json"),
        Path(f"artifacts/private/rq5_llama_mini/tranche{batch:02d}"),
    )


def freeze(batch: int) -> str:
    accepted = set()
    prior_inputs = []
    for number in range(1, batch):
        frozen_path, audit_path, _ = paths(number)
        previous = runner.load(frozen_path)
        audit = runner.load(audit_path)
        if (
            audit["status"] != "PASS" or audit["accepted"] != 3
            or audit["manifest_sha256"] != runner.runtime._sha256(frozen_path)
        ):
            raise ValueError("Earlier Llama tranche requires reconciliation")
        tasks = {cell["instance_id"] for cell in previous["cells"]}
        if len(tasks) != 1 or accepted & tasks:
            raise ValueError("Accepted Llama tranche accounting is inconsistent")
        accepted |= tasks
        prior_inputs.extend([frozen_path, audit_path])

    original = runner.load(paths(1)[0])
    census = Counter(task.split("__", 1)[0] for task in accepted)
    conditions = {row["instance_id"] for row in runner.load(runner.CONDITIONS)["tasks"]}
    cached = {row["instance_id"]: row["base_commit"] for row in runner.load(runner.HARNESS)}
    plan = runner.load(runner.CANDIDATE)["cells"]
    potential = (conditions & {row["instance_id"] for row in plan}) - accepted
    aliases = subprocess.check_output([
        "wsl.exe", "-d", runner.DISTRO, "--", "docker", "images",
        "--format", "{{.Repository}}:{{.Tag}}",
    ], text=True, timeout=45).splitlines()
    unavailable = []
    for task in sorted(potential, key=lambda item: (census[item.split("__", 1)[0]], item)):
        cells = [row for row in plan if row["instance_id"] == task]
        if len(cells) != 3 or any(row["base_commit"] != cached.get(task) for row in cells):
            unavailable.append(task)
            continue
        agent = [a for a in aliases if a.startswith("ghcr.io/epoch-research/") and f".{task}:" in a]
        stem, number = task.split("__", 1)[1].rsplit("-", 1)
        harness = [
            a for a in aliases if a.startswith("swebench/sweb.eval.")
            and a.endswith(f"_{stem}-{number}:latest")
        ]
        if len(agent) == 1 and len(harness) == 1:
            runner.IMAGES = agent[0], harness[0]
            break
        unavailable.append(task)
    else:
        raise ValueError("No unused complete condition block has both pinned local runnable images")

    source = Path(__file__).resolve().relative_to(Path.cwd())
    inputs = original["input_sha256"] | {
        path.as_posix(): runner.runtime._sha256(path) for path in (*prior_inputs, source)
    }
    payload = original | {
        "batch": batch, "frozen_at_utc": now(), "cells": cells, "image_ids": runner.image_ids(),
        "selection": "Fewest accepted tasks in repository, then lexicographic eligible task ID",
        "prior_accepted_task_count": len(accepted), "earlier_unavailable": unavailable,
        "input_sha256": inputs,
    }
    frozen_path = paths(batch)[0]
    write_json(frozen_path, payload)
    return runner.runtime._sha256(frozen_path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    if args.batch < 3:
        cli.error("Use the original frozen launchers for tranches one and two")
    if args.freeze:
        print(freeze(args.batch))
    else:
        runner.FROZEN, runner.AUDIT, runner.RUNS = paths(args.batch)
        runner.IMAGES = tuple(runner.load(runner.FROZEN)["image_ids"])
        print(runner.execute(args.execute)["status"])
