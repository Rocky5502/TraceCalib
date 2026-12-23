"""Freeze and run the terminal panel for the reconciled position-15 baseline."""

from __future__ import annotations

import argparse

from scripts import run_rq3_v2_additional_terminal_panels as panels
from scripts import run_rq3_v2_cohort_baseline as base
from scripts.reconcile_rq3_v2_verified_collection import BASELINE
from scripts.run_rq3_v2_roster16_17_native import verify_additive

BATCH = "07"


def freeze() -> str:
    instance = base.read(base.FROZEN)["task_order"][14]
    verify_additive(instance, BASELINE)
    original = panels.runner.accepted_baseline

    def accepted(target: str):
        if target != instance:
            raise ValueError("This execution freeze covers only roster position 15")
        return BASELINE, base.ROOT / instance / "offline_grade.json", base.read(BASELINE)

    panels.runner.accepted_baseline = accepted
    try:
        return panels.freeze(BATCH, [instance])
    finally:
        panels.runner.accepted_baseline = original


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    if args.freeze:
        print(freeze(), flush=True)
    else:
        result = panels.execute(BATCH, args.execute)
        print(result["status"], flush=True)
        raise SystemExit(int(result["status"] != "SCORED_BATCH"))
