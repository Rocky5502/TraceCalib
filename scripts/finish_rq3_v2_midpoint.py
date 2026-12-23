"""Resume admitted fixed-retry branches under the original remaining native budget."""

from __future__ import annotations

import argparse
import socket
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

from scripts import run_rq3_v2_cohort_baseline as base
from scripts import run_scientific_pilot as runtime
from scripts.preflight_rq3_pro_v2_checkpoint import docker
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_v2_terminal_study import workspace_diff
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage


def freeze(instance: str) -> str:
    root = base.ROOT / instance
    accepted = base.read(root / "mid_actions_acceptance.json")
    control = root / "mid_control" / "acceptance.json"
    if (
        accepted["status"] != "PREPARED_FIXED_RETRY_NATIVE_SUFFIXES"
        or base.read(control)["status"] != "SCORED_MIDPOINT_CONTROL"
    ):
        raise ValueError("Missing accepted action package or restored midpoint control")
    prefix = root / "half_checkpoint.json"
    inputs = [
        root / "mid_actions_acceptance.json",
        root / "mid_actions_freeze.json",
        prefix,
        control,
        root / "mid_control" / "offline_grade.json",
        root / "native_trajectory.json",
        base.FROZEN,
        Path("scripts/finish_rq3_v2_midpoint.py"),
        Path("scripts/run_rq3_v2_midpoint_control.py"),
        Path("scripts/grade_rq3_v2_candidate.py"),
        base.VERIFIERS,
    ]
    for row in accepted["branches"]:
        state = root / "mid_actions" / str(row["budget_completion_tokens"]) / "resume_state.json"
        if base.digest(state.read_bytes()) != row["resume_sha256"]:
            raise ValueError("Fixed-retry state differs from its own receipt")
        if not row["admitted_shell_action"] and base.read(state) != base.read(prefix):
            raise ValueError("Cannot reuse the control after a branch-state change")
        inputs.append(state)
    path = root / "mid_finish_freeze.json"
    base.write_json(
        path,
        {
            "status": "FROZEN_TREATMENT_NATIVE_CONTINUATION",
            "instance_id": instance,
            "frozen_at_utc": base.now(),
            "branches": accepted["branches"],
            "input_sha256": {p.as_posix(): base.digest(p.read_bytes()) for p in inputs},
        },
    )
    return base.digest(path.read_bytes())


def load(instance: str, expected: str) -> tuple[Path, dict]:
    root = base.ROOT / instance
    path = root / "mid_finish_freeze.json"
    if base.digest(path.read_bytes()) != expected:
        raise ValueError("Unexpected midpoint continuation freeze")
    manifest = base.read(path)
    if manifest["instance_id"] != instance or any(
        base.digest(Path(p).read_bytes()) != h for p, h in manifest["input_sha256"].items()
    ):
        raise ValueError("A bound midpoint continuation input changed")
    return root, manifest


def native_suffix(root: Path, branch: Path, output: Path) -> None:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.models import get_model

    from scripts.preflight_rq3_pro_v2_paired_runtime import ProbeEnvironment

    state = base.read(branch / "resume_state.json")
    original = base.read(root / "half_checkpoint.json")
    allowed = {"image_id", "messages"}
    stable = {k: v for k, v in state.items() if k not in allowed}
    if stable != {k: v for k, v in original.items() if k not in allowed}:
        raise ValueError(
            "Intervention changed the six remaining native calls or other native state"
        )
    history = state["messages"]
    if history[: len(original["messages"])] != original["messages"]:
        raise ValueError("Intervention altered original native history")
    config = base.read(root / "native_trajectory.json")["info"]["config"]

    class Restored(DefaultAgent):
        pending = True

        def add_messages(self, *messages):
            if self.pending:
                if list(messages) != history[:2] or self.messages:
                    raise ValueError("Native runner generated a different opening prompt")
                self.pending = False
                return super().add_messages(*history)
            return super().add_messages(*messages)

    with ExitStack() as stack:
        cid = base.launch_capsule(
            stack,
            state["image_id"],
            state["agent_config"]["wall_time_limit_seconds"],
        )
        if docker("inspect", "--format", "{{.Image}}", cid) != state["image_id"]:
            raise ValueError("Treated snapshot is unavailable")
        env = ProbeEnvironment(cid, state["image_id"], state["cwd"])
        settings = config["environment"]
        env.config = env.config.model_copy(
            update={name: settings[name] for name in ("timeout", "env", "interpreter")}
        )
        model = get_model(config={**config["model"], "model_class": "litellm_textbased"})
        agent = Restored(
            model,
            env,
            **state["agent_config"],
            output_path=output / "trajectory.json",
        )
        agent.extra_template_vars = dict(state["extra_template_vars"])
        agent.n_calls, agent.cost = state["n_calls"], state["cost"]
        agent.n_consecutive_format_errors = state["n_consecutive_format_errors"]
        start = time.time()
        agent._start_time = start - state["elapsed_seconds"]
        final = agent.run(state["extra_template_vars"]["task"])
        elapsed = time.time() - start
        calls = agent.n_calls - state["n_calls"]
        if (
            final["exit_status"] not in base.SUPPORTED_EXITS
            or not 0 <= calls <= state["agent_config"]["step_limit"] - state["n_calls"]
            or agent.messages[: len(history)] != history
        ):
            raise ValueError("Midpoint native suffix violated its restored context or budget")
        patch = final.get("submission", "").encode()
        if not patch.strip():
            patch = workspace_diff(cid, state["cwd"])
        (output / "candidate.diff").write_bytes(patch)
        base.write_json(
            output / "native_suffix.json",
            {
                "completed_native_calls": calls,
                "wall_seconds": elapsed,
                "prefix_messages": len(history),
                "public_test_commands": sum(
                    bool(base.PUBLIC_TEST.search(c)) for c in env.dispatched
                ),
                "candidate_sha256": base.digest(patch),
                "exit_status": final["exit_status"],
            },
        )


def grade(instance: str, root: Path, output: Path) -> None:
    from scripts.grade_rq3_v2_candidate import grade_candidate

    patch = output / "candidate.diff"
    sha = base.digest(patch.read_bytes())
    if sha != base.read(output / "native_suffix.json")["candidate_sha256"]:
        raise ValueError("Native treatment candidate changed before grading")
    for cache in (root / "offline_grade.json", root / "mid_control" / "offline_grade.json"):
        prior = base.read(cache)
        if prior["candidate_sha256"] == sha:
            base.write_json(output / "offline_grade.json", prior | {"grade_reused": True})
            return
    [task] = [row for row in base.read(base.COHORT)["tasks"] if row["instance_id"] == instance]
    task = task | {"image": f"{base.REPOSITORY}@{task['image_digest']}"}
    entries = base.read(base.VERIFIERS)["entries"][instance]
    result = grade_candidate(
        task,
        Path("artifacts/private/rq3_v2/cohort_verifiers") / instance,
        {k: v["sha256"] for k, v in entries.items()},
        patch,
        sha,
        output / "grade",
    )
    base.write_json(output / "offline_grade.json", result | {"grade_reused": False})


def wsl(mode: str, instance: str, expected: str, budget: int, log: Path) -> None:
    with log.open("xb") as stream:
        subprocess.run(
            [
                "wsl.exe",
                "-d",
                base.DISTRO,
                "--cd",
                runtime._wsl_path(Path.cwd()),
                "env",
                "PYTHONPATH=.:src:scripts:external/mini-swe-agent/src",
                "MSWEA_SILENT_STARTUP=1",
                "MSWEA_GLOBAL_CONFIG_DIR=/tmp/tracecalib-rq3-v2-no-provider",
                "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1",
                "LITELLM_LOCAL_MODEL_COST_MAP=True",
                ".venv-agents-wsl/bin/python",
                "-m",
                "scripts.finish_rq3_v2_midpoint",
                f"--{mode}",
                instance,
                "--expected",
                expected,
                "--budget",
                str(budget),
            ],
            check=True,
            timeout=1500,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )


def execute(instance: str, expected: str) -> dict:
    root, manifest = load(instance, expected)
    out = root / "mid_finish"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", base.PORT))
    out.mkdir(exist_ok=False)
    control = base.read(root / "mid_control" / "acceptance.json")
    [task] = [row for row in base.read(base.COHORT)["tasks"] if row["instance_id"] == instance]
    rows = [{
        "budget_completion_tokens": 0,
        "resolved": control["resolved"],
        "control_reused": True,
    }]
    admitted = [row for row in manifest["branches"] if row["admitted_shell_action"]]
    status = "UNSCORED_FIXED_RETRY_CONTINUATION"
    error = None
    try:
        if admitted:
            model = load_yaml("configs/models.yaml")["local_models"][base.MODEL_KEY]
            if model["model_id"] != base.MODEL or model["revision"] != base.REVISION:
                raise ValueError("Native treatment requires the exact pinned model")
            source = resolve_model_source(
                base.MODEL_KEY,
                model,
                base.read(Path("artifacts/local_models.json")),
                base.read(Path("artifacts/model_access_manifest.json")),
                runtime._wsl_path,
            )
            server = out / "server"
            shared = server / f"{base.MODEL_KEY}.requests.jsonl"
            with ExitStack() as stack:
                process, pid = runtime._start_server(
                    repository=Path.cwd(),
                    distribution=base.DISTRO,
                    model_key=base.MODEL_KEY,
                    model_snapshot=source,
                    served_model_name=base.MODEL,
                    port=base.PORT,
                    context_tokens=base.CONTEXT,
                    stack=stack,
                    server_root=server,
                    record_token_uncertainty=True,
                )
                try:
                    runtime._wait_for_model(
                        f"http://127.0.0.1:{base.PORT}/v1", base.MODEL, process, 360
                    )
                    for row in admitted:
                        budget = row["budget_completion_tokens"]
                        branch = out / str(budget)
                        branch.mkdir()
                        offset = shared.stat().st_size if shared.exists() else 0
                        wsl("worker", instance, expected, budget, branch / "worker.log")
                        new = shared.read_bytes()[offset:] if shared.exists() else b""
                        (branch / "suffix_requests.jsonl").write_bytes(new)
                finally:
                    runtime._stop_server(process, pid, base.DISTRO, base.MODEL_KEY)
        for row in manifest["branches"]:
            budget = row["budget_completion_tokens"]
            if not row["admitted_shell_action"]:
                rows.append(row | {"resolved": control["resolved"], "control_reused": True})
                continue
            branch = out / str(budget)
            receipt = base.read(branch / "native_suffix.json")
            log = branch / "suffix_requests.jsonl"
            usage = request_log_usage(log)
            if usage["requests"] != receipt["completed_native_calls"]:
                raise ValueError("Native suffix count and server receipts differ")
            if usage["requests"]:
                raw = base.read(branch / "trajectory.json")["messages"][
                    receipt["prefix_messages"] :
                ]
                adapter = MiniSweAgentAdapter(
                    AdapterContext(
                        f"{instance}-fixed-{budget}",
                        instance,
                        task["repo"],
                        "mini_swe_agent",
                        base.MODEL,
                        "local_transformers",
                        base.read(base.FROZEN)["seed"],
                    )
                )
                verify_native_receipts(
                    adapter.normalize_messages(recover_format_rejections(raw)),
                    log,
                    usage["requests"],
                )
            wsl("grade", instance, expected, budget, branch / "grade.log")
            rows.append(
                row
                | {
                    "native_suffix": receipt,
                    "native_usage": usage,
                    "resolved": base.read(branch / "offline_grade.json")["resolved"],
                    "control_reused": False,
                }
            )
        status = "SCORED_FIXED_RETRY_MIDPOINT_PANEL"
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    result = {
        "status": status,
        "rows": rows,
        "error": error,
        "completed_at_utc": base.now(),
        "manifest_sha256": expected,
    }
    base.write_json(out / "acceptance.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", metavar="INSTANCE")
    mode.add_argument("--execute", metavar="INSTANCE")
    mode.add_argument("--worker", metavar="INSTANCE")
    mode.add_argument("--grade", metavar="INSTANCE")
    cli.add_argument("--expected")
    cli.add_argument("--budget", type=int, choices=[512, 1024])
    args = cli.parse_args()
    if args.freeze:
        print(freeze(args.freeze))
    elif args.execute:
        result = execute(args.execute, args.expected)
        print(result["status"])
        raise SystemExit(int(result["status"] != "SCORED_FIXED_RETRY_MIDPOINT_PANEL"))
    else:
        name = args.worker or args.grade
        root, _ = load(name, args.expected)
        directory = root / "mid_finish" / str(args.budget)
        if args.worker:
            native_suffix(root, root / "mid_actions" / str(args.budget), directory)
        else:
            grade(name, root, directory)
