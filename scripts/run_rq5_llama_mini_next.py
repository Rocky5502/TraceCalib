"""Select and run the next monitored task block after an accepted first tranche."""

import argparse
import json
import subprocess
from pathlib import Path

from scripts import run_rq5_llama_mini_extension as first
from scripts.run_rq3_action_admission_gate import now
from scripts.run_rq3_pro_v2_live_pair import write_json

FIRST_AUDIT = Path("artifacts/audits/rq5_llama_mini_tranche01.json")
FIRST_FREEZE = first.FROZEN
NEXT_AUDIT = Path("artifacts/audits/rq5_llama_mini_tranche02.json")
NEXT_FREEZE = Path("artifacts/protocol_amendments/rq5-llama31-mini-bounded-v2.json")
NEXT_RUNS = Path("artifacts/private/rq5_llama_mini/tranche02")


def select() -> tuple[list[dict], tuple[str, str], list[str]]:
    acceptance = first.load(FIRST_AUDIT)
    approved = first.load(FIRST_FREEZE)
    if (
        acceptance["status"] != "PASS" or acceptance["accepted"] != 3
        or acceptance["manifest_sha256"] != first.runtime._sha256(FIRST_FREEZE)
    ):
        raise ValueError("The first operational gate must pass before scale")
    consumed = {row["instance_id"] for row in approved["cells"]}
    origin = {instance.split("__", 1)[0] for instance in consumed}
    rows = first.load(first.CANDIDATE)["cells"]
    condition_tasks = {row["instance_id"] for row in first.load(first.CONDITIONS)["tasks"]}
    support = {row["instance_id"]: row["base_commit"] for row in first.load(first.HARNESS)}
    aliases = subprocess.check_output([
        "wsl.exe", "-d", first.DISTRO, "--", "docker", "images",
        "--format", "{{.Repository}}:{{.Tag}}",
    ], text=True, timeout=45).splitlines()
    unavailable = []
    for task in sorted(condition_tasks.intersection(row["instance_id"] for row in rows) - consumed):
        if task.split("__", 1)[0] in origin:
            continue
        group = [row for row in rows if row["instance_id"] == task]
        if len(group) != 3 or any(row["base_commit"] != support.get(task) for row in group):
            unavailable.append(task)
            continue
        agent = [a for a in aliases if a.startswith("ghcr.io/epoch-research/") and f".{task}:" in a]
        stem, number = task.split("__", 1)[1].rsplit("-", 1)
        harness = [
            a for a in aliases if a.startswith("swebench/sweb.eval.")
            and a.endswith(f"_{stem}-{number}:latest")
        ]
        if len(agent) == 1 and len(harness) == 1:
            return group, (agent[0], harness[0]), unavailable
        unavailable.append(task)
    raise ValueError("Neither selected-task image pair was available outside the initial repo")


def freeze() -> str:
    cells, images, earlier_unavailable = select()
    first.IMAGES = images
    frozen = first.load(FIRST_FREEZE)
    frozen.update(
        frozen_at_utc=now(), cells=cells, image_ids=first.image_ids(),
        selection="First lexicographic fully reviewed, locally cached task from a different repo",
        first_tranche_audit_sha256=first.runtime._sha256(FIRST_AUDIT),
        earlier_unavailable=earlier_unavailable,
    )
    for path in (FIRST_AUDIT, FIRST_FREEZE, Path(__file__).resolve().relative_to(Path.cwd())):
        frozen["input_sha256"][path.as_posix()] = first.runtime._sha256(path)
    write_json(NEXT_FREEZE, frozen)
    return first.runtime._sha256(NEXT_FREEZE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    if args.freeze:
        print(freeze())
    else:
        receipt = json.loads(NEXT_FREEZE.read_bytes())
        first.IMAGES = tuple(receipt["image_ids"])
        first.FROZEN, first.AUDIT, first.RUNS = NEXT_FREEZE, NEXT_AUDIT, NEXT_RUNS
        print(first.execute(args.execute)["status"])
