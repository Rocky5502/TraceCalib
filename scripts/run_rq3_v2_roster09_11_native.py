"""Freeze and run the screened RQ3 native baseline tranche at roster positions 9-11."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts import run_rq3_v2_native_tranche as runner
from scripts.continue_rq3_v2_baselines import SCOPE_HOLD, check_predecessor

ROOT = runner.ROOT.with_name("native_tranche_roster09_11")
FREEZE = ROOT / "freeze.json"
SCREENED_PROMPTS = (
    "b2470371b64c602a2b3a8d788e6bda9cfc41c1cb11ddb97f11b12f63899bc30c",
    "ba87c512f82599926576d6d24ae0b099c1d2807601a879dc0413ecb4f5bdb1b5",
    "1aca256f141a81af33b9cec728445b719f7fdce3497e6390e8084c1b93f6738a",
)


def freeze() -> str:
    base = runner.base
    frozen_sha = base.digest(base.FROZEN.read_bytes())
    order = base.read(base.FROZEN)["task_order"]
    hold = base.read(SCOPE_HOLD)
    for instance in order[:8]:
        prior = base.ROOT / instance
        if instance == hold["instance_id"] and not prior.exists():
            _, _, prompt = base.exact_inputs(instance, frozen_sha)
            if (
                hold["status"] != "PENDING_DEFENSIVE_EXECUTION_PROTOCOL"
                or hold["excluded_from_frozen_cohort"]
                or base.digest(prompt.read_bytes()) != hold["prompt_sha256"]
            ):
                raise ValueError("The defensive execution hold differs from its frozen receipt")
            continue
        check_predecessor(prior)

    tasks = []
    inputs = [
        Path(__file__).relative_to(Path.cwd()),
        runner.SCRIPT,
        base.FROZEN,
        base.COHORT,
        SCOPE_HOLD,
        Path("scripts/continue_rq3_v2_baselines.py"),
        Path("scripts/verify_rq3_v2_cohort_image.py"),
        Path("scripts/serve_local_openai.py"),
        Path("scripts/run_scientific_pilot.py"),
    ]
    for instance, prompt_sha in zip(order[8:11], SCREENED_PROMPTS, strict=True):
        _, task, prompt = base.exact_inputs(instance, frozen_sha)
        if base.digest(prompt.read_bytes()) != prompt_sha:
            raise ValueError("The prompt differs from the screened scope")
        if (base.ROOT / instance).exists():
            raise ValueError("A scheduled task already has a receipt or an incomplete attempt")
        tasks.append(
            {
                "instance_id": instance,
                "image": f"{base.REPOSITORY}@{task['image_digest']}",
                "image_bytes": task["compressed_layer_bytes"],
                "base_commit": task["base_commit"],
            }
        )
        inputs.append(prompt)

    ROOT.mkdir(parents=True, exist_ok=False)
    base.write_json(
        FREEZE,
        {
            "status": "FROZEN_NATIVE_TRANCHE_V1",
            "frozen_at_utc": base.now(),
            "baseline_freeze_sha256": frozen_sha,
            "tasks": tasks,
            "runner_model_reloads": 1,
            "scientific_parameters_changed": False,
            "input_sha256": {path.as_posix(): base.digest(path.read_bytes()) for path in inputs},
        },
    )
    return base.digest(FREEZE.read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    if args.freeze:
        print(freeze())
    else:
        runner.ROOT, runner.FREEZE = ROOT, FREEZE
        result = runner.execute(args.execute)
        print(result["status"])
        raise SystemExit(int(result["status"] != "SCORED_NATIVE_TRANCHE"))
