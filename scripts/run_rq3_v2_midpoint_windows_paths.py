"""Run the frozen midpoint steps across Windows' legacy path-length limit."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts import finish_rq3_v2_midpoint as finish
from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_midpoint_control as control
from scripts import run_scientific_pilot as runtime

CONTROL_13 = Path("artifacts/audits/rq3_v2_roster13_midpoint_control_path_reconciled.json")
SCRIPT = Path("scripts/run_rq3_v2_midpoint_windows_paths.py")
PREFIX = "\\\\?\\"


def extended(path: Path) -> Path:
    return Path(PREFIX + str(path.absolute()).removeprefix(PREFIX))


def accepted_control(root: Path) -> Path:
    original = root / "mid_control/acceptance.json"
    recovered = root / "mid_control/acceptance.reconciled.json"
    record = base.read(recovered)
    public = base.read(CONTROL_13)
    if (
        record["status"] != "SCORED_MIDPOINT_CONTROL"
        or record["original_unscored_receipt_sha256"] != base.digest(original.read_bytes())
        or public["private_recovery_sha256"] != base.digest(recovered.read_bytes())
        or record["model_calls_added"] != 0
    ):
        raise ValueError("Recovered control is unverified")
    return recovered


def bind_control(root: Path, recovered: Path) -> None:
    original = extended(root / "mid_control/acceptance.json")
    read = base.read

    def read_with_recovered_control(path: Path) -> dict:
        return read(recovered if extended(path) == original else path)

    base.read = read_with_recovered_control


def freeze_recovered_finish(instance: str) -> str:
    root = base.ROOT / instance
    path = root / "mid_finish_freeze.json"
    if path.exists() or (root / "mid_finish").exists():
        raise ValueError("Preserve existing frozen execution artifacts")
    recovered = accepted_control(root)
    bind_control(root, recovered)
    write = base.write_json

    def write_bound(target: Path, payload: dict) -> None:
        if target == path:
            for item in (recovered, CONTROL_13, SCRIPT):
                payload["input_sha256"][item.as_posix()] = base.digest(item.read_bytes())
        write(target, payload)

    base.write_json = write_bound
    return finish.freeze(instance)


def execute(instance: str, stage: str, expected: str, position: int) -> dict:
    path_to_wsl = runtime._wsl_path
    runtime._wsl_path = lambda path: path_to_wsl(Path(str(path).removeprefix(PREFIX)))
    root = base.ROOT / instance
    if stage == "control":
        base.ROOT = extended(base.ROOT)
        return control.execute(instance, expected)
    if position == 13:
        recovered = accepted_control(root)
        _, plan = finish.load(instance, expected)
        if plan["input_sha256"].get(recovered.as_posix()) != base.digest(recovered.read_bytes()):
            raise ValueError("Treatment freeze must bind the additive control receipt")
        bind_control(root, recovered)
    load = finish.load

    def load_extended(name: str, checksum: str) -> tuple[Path, dict]:
        output, plan = load(name, checksum)
        return extended(output), plan

    finish.load = load_extended
    return finish.execute(instance, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("position", type=int, choices=(13, 14))
    parser.add_argument("stage", choices=("control", "freeze-recovered-finish", "finish"))
    parser.add_argument("--expected")
    args = parser.parse_args()
    task = base.read(base.FROZEN)["task_order"][args.position - 1]
    if args.stage == "freeze-recovered-finish":
        if args.position != 13:
            parser.error("Position 13 is the only additive control recovery")
        print(freeze_recovered_finish(task), flush=True)
    else:
        if not args.expected:
            parser.error("Approved stage requires an exact expected hash")
        report = execute(task, args.stage, args.expected, args.position)
        print(report["status"], flush=True)
        raise SystemExit(int(not report["status"].startswith("SCORED_")))
