"""Route position-17 interventions through the authorized offline grader."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from scripts import finish_rq3_v2_midpoint as finish
from scripts import plan_rq3_v2_cohort_actions as plan
from scripts import run_rq3_v2_additional_terminal_panels as terminal
from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_rq3_v2_midpoint_actions as actions
from scripts import run_rq3_v2_midpoint_control as control
from scripts import run_rq3_v2_midpoint_windows_paths as windows
from scripts import run_rq3_v2_roster17_sanitized as sanitized

SCRIPT = Path("scripts/run_rq3_v2_roster17_sanitized_panels.py")
BATCH = "09"


def scope() -> tuple[str, Path]:
    _, task, gate = sanitized.inputs()
    instance = task["instance_id"]
    root = base.ROOT / instance
    result = base.read(root / "acceptance.json")
    grade = base.read(root / "offline_grade.json")
    acceptance = base.read(sanitized.ROOT / "acceptance.json")
    if (
        result["status"] != "SCORED_FROZEN_BASELINE"
        or acceptance["status"] != "SCORED_NATIVE_TRANCHE"
        or acceptance["results"] != [result]
        or result["image_receipt_sha256"] != sanitized.hygiene.sha(sanitized.hygiene.RECEIPT)
        or result["native"]["candidate_sha256"] != grade["candidate_sha256"]
        or grade["image"] != gate["image"]
        or grade["base_commit"] != gate["base_commit"]
    ):
        raise ValueError("Position 17 needs its accepted sanitized baseline")
    return instance, root


def bind_manifest(path: Path) -> str:
    expected = sanitized.hygiene.sha(path)
    base.write_json(
        path.with_suffix(".sanitation.json"),
        {
            "freeze_sha256": expected,
            "inputs": {
                source.as_posix(): sanitized.hygiene.sha(source)
                for source in (
                    SCRIPT,
                    sanitized.SCRIPT,
                    sanitized.hygiene.RECEIPT,
                    sanitized.ROOT / "acceptance.json",
                )
            },
        },
    )
    return expected


def require_binding(path: Path, expected: str) -> None:
    binding = base.read(path.with_suffix(".sanitation.json"))
    if (
        binding["freeze_sha256"] != expected
        or sanitized.hygiene.sha(path) != expected
        or any(sanitized.hygiene.sha(Path(p)) != h for p, h in binding["inputs"].items())
    ):
        raise ValueError("The sanitized launch differs from its frozen binding")


def prepare() -> str:
    instance, root = scope()
    path = root / "policy_decisions.json"
    decision = plan.build(instance)
    if not path.exists():
        base.write_json(path, decision)
    elif base.read(path) != decision:
        raise ValueError("Preserve the original policy decision")
    batch = terminal.bound_batch(BATCH)
    manifest = batch / "freeze.json"
    if not manifest.exists():
        terminal.freeze(BATCH, [instance])
    elif set(base.read(manifest)["panels"]) != {instance} or (batch / "server").exists():
        raise ValueError("Existing position-17 terminal attempt must be preserved")
    return bind_manifest(manifest)


class GradeRedirect:
    """Redirect only a frozen position-17 WSL worker that starts a fresh grader."""

    def __init__(self, process, module: str, expected_args: tuple[str, str]):
        self.process = process
        self.module = module
        self.expected_args = expected_args

    def __getattr__(self, name: str):
        return getattr(self.process, name)

    def run(self, command, *args, **kwargs):
        if isinstance(command, list) and self.module in command:
            offset = command.index(self.module)
            if tuple(command[offset + 1 : offset + 3]) == self.expected_args:
                command = [
                    *command[:offset],
                    "scripts.run_rq3_v2_roster17_sanitized_panels",
                    "--grader-module",
                    self.module,
                    *command[offset + 1 :],
                ]
        return self.process.run(command, *args, **kwargs)


def kickoff(phase: str, expected: str) -> dict:
    instance, root = scope()
    path = (
        terminal.bound_batch(BATCH) / "freeze.json"
        if phase == "terminal"
        else root / f"mid_{phase}_freeze.json"
    )
    require_binding(path, expected)
    if phase == "terminal":
        module, name, flag = terminal, "run_rq3_v2_additional_terminal_panels", "--worker"
        run = partial(terminal.execute, BATCH, expected)
    elif phase == "control":
        module, name, flag = control, "run_rq3_v2_midpoint_control", "--grade"
        run = partial(windows.execute, instance, "control", expected, 17)
    elif phase == "finish":
        module, name, flag = finish, "finish_rq3_v2_midpoint", "--grade"
        run = partial(windows.execute, instance, "finish", expected, 17)
    else:
        return actions.execute(instance, expected)
    prior = module.subprocess
    module.subprocess = GradeRedirect(prior, f"scripts.{name}", (flag, instance))
    try:
        return run()
    finally:
        module.subprocess = prior


@contextmanager
def guarded_grader(candidate: dict, gate: dict):
    grader = sanitized.grader
    original = grader.start_isolated

    def guarded(stack, image):
        if image != candidate["image"]:
            raise ValueError("The fresh grader must use the exact position-17 image")
        cid = original(stack, image)
        if sanitized.hygiene.clean(cid, image, candidate) != gate["daemon_image_id"]:
            raise ValueError("The grader image differs from the verified pristine gate")
        return cid

    grader.start_isolated = guarded
    try:
        yield
    finally:
        grader.start_isolated = original


def grade_child(args) -> None:
    instance, root = scope()
    if (args.worker or args.grade) != instance:
        raise ValueError("Only position 17 may use the sanitized grader")
    candidate, _, gate = sanitized.inputs()
    with guarded_grader(candidate, gate):
        if args.grader_module == "scripts.run_rq3_v2_additional_terminal_panels":
            if args.batch != BATCH or args.worker != instance:
                raise ValueError("Unexpected terminal worker scope")
            require_binding(terminal.bound_batch(BATCH) / "freeze.json", args.expected)
            terminal.bind_runner(BATCH)
            terminal.runner.worker(instance, args.expected)
        elif args.grader_module == "scripts.run_rq3_v2_midpoint_control":
            require_binding(root / "mid_control_freeze.json", args.expected)
            control.grade(instance, args.expected)
        elif args.grader_module == "scripts.finish_rq3_v2_midpoint":
            require_binding(root / "mid_finish_freeze.json", args.expected)
            root, _ = finish.load(instance, args.expected)
            finish.grade(instance, root, root / "mid_finish" / str(args.budget))
        else:
            raise ValueError("Unknown sanctioned position-17 grader")


def prepare_midpoint() -> None:
    instance, root = scope()
    receipt = root / "midpoint_restore_audit.json"
    target = root / "midpoint_next_phases.json"
    if any(
        p.exists()
        for p in (target, root / "mid_actions_freeze.json", root / "mid_control_freeze.json")
    ):
        raise ValueError("Existing midpoint phase manifests are immutable")
    actions.RESTORE = control.MIDPOINT_AUDIT = receipt
    actions.freeze(instance)
    control.freeze(instance)
    base.write_json(
        target,
        {
            "status": "FROZEN_OUTCOME_BLIND_MIDPOINT_PHASES",
            "instance_id": instance,
            "actions_freeze_sha256": bind_manifest(root / "mid_actions_freeze.json"),
            "control_freeze_sha256": bind_manifest(root / "mid_control_freeze.json"),
            "midpoint_restore_sha256": sanitized.hygiene.sha(receipt),
            "created_at_utc": base.now(),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--prepare-midpoint", action="store_true")
    mode.add_argument("--freeze-finish", action="store_true")
    mode.add_argument("--run", choices=("terminal", "actions", "control", "finish"))
    mode.add_argument("--grader-module")
    cli.add_argument("--expected")
    cli.add_argument("--batch")
    cli.add_argument("--budget", type=int, choices=(512, 1024))
    cli.add_argument("--worker")
    cli.add_argument("--grade")
    args = cli.parse_args()
    if args.prepare:
        print(prepare(), flush=True)
    elif args.prepare_midpoint:
        prepare_midpoint()
    elif args.freeze_finish:
        instance, root = scope()
        if (root / "mid_finish_freeze.json").exists():
            raise ValueError("Preserve the original midpoint finish freeze")
        finish.freeze(instance)
        print(bind_manifest(root / "mid_finish_freeze.json"), flush=True)
    elif args.run:
        result = kickoff(args.run, args.expected)
        print(result["status"], flush=True)
        raise SystemExit(int(not result["status"].startswith(("SCORED_", "PREPARED_"))))
    else:
        grade_child(args)
