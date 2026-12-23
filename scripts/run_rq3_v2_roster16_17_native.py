"""Resume the next two screened RQ3 baselines after additive census recovery."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_native_tranche as runner
from scripts.continue_rq3_v2_baselines import SCOPE_HOLD, check_predecessor
from scripts.reconcile_rq3_v2_partial_census import RECONCILED
from scripts.reconcile_rq3_v2_verified_collection import APPROVAL, BASELINE, CANDIDATE, sha

ROOT = runner.ROOT.with_name("native_tranche_roster16_17")
FREEZE = ROOT / "freeze.json"
ADDITIVE = {
    10: Path("artifacts/audits/rq3_v2_roster10_candidate_code_reconciled.json"),
    13: Path("artifacts/audits/rq3_v2_roster13_missing_module_reconciled.json"),
    14: RECONCILED,
    15: BASELINE,
}
SCREENED = (
    "efd1bebd046ae0bcf8337f99b7126a7dd009a83eccc644a122072c3c18a04d9d",
    "0da3bde74740b62d0a740bf7d45887532121fdc94c2800e2e7fe0d68d2fbca32",
)


def verify_additive(instance: str, path: Path) -> None:
    root = base.ROOT / instance
    grade = base.read(path)
    cached = root / "offline_grade.json"
    expected_cache = grade.get("private_receipt_sha256", sha(path))
    if "derived_receipt_sha256" in grade:
        if grade["derived_receipt_sha256"] != sha(root / "candidate_code_reconciled_baseline.json"):
            raise ValueError("Candidate-code reconciliation receipt changed")
        cached_grade = base.read(cached)
        expected_cache = grade["fresh_reconciliation_sha256"]
        if cached_grade["candidate_sha256"] != grade["candidate_sha256"]:
            raise ValueError("Candidate-code cache binds a different patch")
    if (
        grade["instance_id"] != instance
        or grade["status"] != "SCORED_FROZEN_BASELINE"
        or grade.get("original_attempt_sha256", grade.get("before_sha256")) != sha(root / "acceptance.json")
        or grade["candidate_sha256"] != sha(root / "candidate.diff")
        or expected_cache != sha(cached)
        or grade["reward"] != 0
        or grade["strict_census_eligible"]
    ):
        raise ValueError("Additive grade does not bind the unmodified screened baseline")


def freeze() -> str:
    expected = sha(base.FROZEN)
    order = base.read(base.FROZEN)["task_order"]
    hold = base.read(SCOPE_HOLD)
    for position, instance in enumerate(order[:15], 1):
        if instance == hold["instance_id"]:
            _, _, prompt = base.exact_inputs(instance, expected)
            if (
                (base.ROOT / instance).exists()
                or hold["status"] != "PENDING_DEFENSIVE_EXECUTION_PROTOCOL"
                or hold["excluded_from_frozen_cohort"]
                or sha(prompt) != hold["prompt_sha256"]
            ):
                raise ValueError("Frozen defensive hold no longer matches")
        elif position in ADDITIVE:
            verify_additive(instance, ADDITIVE[position])
        else:
            check_predecessor(base.ROOT / instance)

    inputs = [
        Path("scripts/run_rq3_v2_roster16_17_native.py"), runner.SCRIPT,
        base.FROZEN, base.COHORT, base.VERIFIERS, SCOPE_HOLD, APPROVAL, CANDIDATE,
        *ADDITIVE.values(),
        Path("scripts/verify_rq3_v2_cohort_image.py"),
        Path("scripts/serve_local_openai.py"),
        Path("scripts/run_scientific_pilot.py"),
    ]
    tasks = []
    for instance, expected_prompt in zip(order[15:17], SCREENED, strict=True):
        _, task, prompt = base.exact_inputs(instance, expected)
        if sha(prompt) != expected_prompt or (base.ROOT / instance).exists():
            raise ValueError("The next screened task is changed or has already started")
        tasks.append({
            "instance_id": instance, "image": f"{base.REPOSITORY}@{task['image_digest']}",
            "image_bytes": task["compressed_layer_bytes"], "base_commit": task["base_commit"],
        })
        inputs.append(prompt)
    ROOT.mkdir(parents=True, exist_ok=False)
    base.write_json(FREEZE, {
        "status": "FROZEN_NATIVE_TRANCHE_V1", "frozen_at_utc": base.now(),
        "baseline_freeze_sha256": expected, "tasks": tasks, "runner_model_reloads": 1,
        "scientific_parameters_changed": False,
        "input_sha256": {path.as_posix(): sha(path) for path in inputs},
    })
    return sha(FREEZE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = cli.parse_args()
    runner.ROOT, runner.FREEZE = ROOT, FREEZE
    if args.freeze:
        print(freeze(), flush=True)
    else:
        result = runner.execute(args.execute)
        print(result["status"], flush=True)
        raise SystemExit(int(result["status"] != "SCORED_NATIVE_TRANCHE"))
