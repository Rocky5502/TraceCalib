"""Continue the matched no-intervention control from the frozen actual midpoint."""

from __future__ import annotations

import argparse
import socket
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

from scripts import run_rq3_v2_cohort_baseline as baseline
from scripts import run_scientific_pilot as runtime
from scripts.preflight_rq3_pro_v2_checkpoint import docker
from scripts.run_full_study import resolve_model_source
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.config import load_yaml
from tracecalib.instrumentation.uncertainty import request_log_usage

MIDPOINT_AUDIT = Path("artifacts/audits/rq3_v2_first_midpoint_restore.json")


def freeze(instance: str) -> str:
    root = baseline.ROOT / instance
    midpoint = baseline.read(MIDPOINT_AUDIT)
    state = root / "half_checkpoint.json"
    if (
        midpoint["status"] != "PASS_ACTUAL_MIDPOINT_RESTORE_AND_USAGE"
        or midpoint["instance_id"] != instance
        or midpoint["matched_checkpoint_sha256"] != baseline.digest(state.read_bytes())
    ):
        raise ValueError("Expected the verified matched six-call snapshot")
    target = root / "mid_control_freeze.json"
    baseline.write_json(
        target,
        {
            "status": "FROZEN_MATCHED_MIDPOINT_NO_INTERVENTION",
            "instance_id": instance,
            "frozen_at_utc": baseline.now(),
            "remaining_native_calls": midpoint["remaining_native_calls"],
            "remaining_native_wall_seconds": midpoint["remaining_native_wall_seconds"],
            "same_control_for_budget_caps": [0, 512, 1024],
            "note": (
                "Under all three caps this control takes no additional intervention. Restore and "
                "execute its native suffix once. Preserve added intervention usage at zero."
            ),
            "inputs": {
                p.as_posix(): baseline.digest(p.read_bytes())
                for p in (
                    MIDPOINT_AUDIT,
                    state,
                    root / "native_trajectory.json",
                    root / "offline_grade.json",
                    baseline.FROZEN,
                    Path("scripts/run_rq3_v2_midpoint_control.py"),
                    Path("external/mini-swe-agent/src/minisweagent/agents/default.py"),
                )
            },
        },
    )
    return baseline.digest(target.read_bytes())


def load(instance: str, expected: str) -> dict:
    path = baseline.ROOT / instance / "mid_control_freeze.json"
    if baseline.digest(path.read_bytes()) != expected:
        raise ValueError("Unexpected matched-control freeze")
    manifest = baseline.read(path)
    if manifest["instance_id"] != instance or any(
        baseline.digest(Path(path).read_bytes()) != digest
        for path, digest in manifest["inputs"].items()
    ):
        raise ValueError("A frozen matched-control input changed")
    return manifest


def worker(instance: str, expected: str) -> None:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.models import get_model

    from scripts.preflight_rq3_pro_v2_paired_runtime import ProbeEnvironment

    manifest = load(instance, expected)
    root = baseline.ROOT / instance
    out = root / "mid_control"
    state = baseline.read(root / "half_checkpoint.json")
    previous = baseline.read(root / "native_trajectory.json")["info"]["config"]
    model_config = previous["model"]
    if (
        model_config["model_name"] != f"openai/{baseline.MODEL}"
        or model_config["model_kwargs"]["api_base"] != f"http://127.0.0.1:{baseline.PORT}/v1"
    ):
        raise ValueError("Native continuation must use the same local Mistral endpoint")

    class RestoredAgent(DefaultAgent):
        awaiting_initial_messages = True

        def add_messages(self, *messages):
            if self.awaiting_initial_messages:
                if list(messages) != state["messages"][:2] or self.messages:
                    raise ValueError("Native resume regenerated a different task prefix")
                self.awaiting_initial_messages = False
                return super().add_messages(*state["messages"])
            return super().add_messages(*messages)

    with ExitStack() as stack:
        cid = baseline.launch_capsule(
            stack,
            state["image_id"],
            state["agent_config"]["wall_time_limit_seconds"],
        )
        if docker("inspect", "--format", "{{.Image}}", cid) != state["image_id"]:
            raise ValueError("Restored midpoint workspace image differs")
        env = ProbeEnvironment(cid, state["image_id"], state["cwd"])
        driver = previous["environment"]
        env.config = env.config.model_copy(
            update={
                "timeout": driver["timeout"],
                "env": driver["env"],
                "interpreter": driver["interpreter"],
            }
        )
        model = get_model(config={**model_config, "model_class": "litellm_textbased"})
        agent = RestoredAgent(
            model, env, **state["agent_config"], output_path=out / "trajectory.json"
        )
        if agent.config.model_dump(mode="json", exclude={"output_path"}) != state["agent_config"]:
            raise ValueError("Restored native agent configuration changed")
        agent.extra_template_vars = dict(state["extra_template_vars"])
        agent.n_calls = state["n_calls"]
        agent.cost = state["cost"]
        agent.n_consecutive_format_errors = state["n_consecutive_format_errors"]
        start = time.time()
        agent._start_time = start - state["elapsed_seconds"]
        result = agent.run(state["extra_template_vars"]["task"])
        elapsed = time.time() - start
        calls = agent.n_calls - state["n_calls"]
        if (
            result["exit_status"] not in baseline.SUPPORTED_EXITS
            or not 0 <= calls <= manifest["remaining_native_calls"]
        ):
            raise ValueError("Matched control exceeded remaining native calls or failed at runtime")
        if agent.messages[: len(state["messages"])] != state["messages"]:
            raise ValueError("Resumed control changed its intact midpoint prefix")
        patch = result.get("submission", "").encode()
        if not patch.strip():
            patch = subprocess.run(
                [
                    "docker",
                    "exec",
                    "-w",
                    state["cwd"],
                    cid,
                    "git",
                    "-c",
                    "core.fileMode=false",
                    "diff",
                    "--binary",
                    "HEAD",
                    "--",
                    ".",
                    ":(exclude)patch.txt",
                ],
                capture_output=True,
                check=True,
                timeout=60,
            ).stdout
        (out / "candidate.diff").write_bytes(patch)
        baseline.write_json(
            out / "suffix_receipt.json",
            {
                "native_calls": calls,
                "wall_seconds": elapsed,
                "public_test_commands": sum(
                    bool(baseline.PUBLIC_TEST.search(c)) for c in env.dispatched
                ),
                "exit_status": result["exit_status"],
                "candidate_sha256": baseline.digest(patch),
                "preserved_prefix_messages": len(state["messages"]),
            },
        )


def grade(instance: str, expected: str) -> None:
    from scripts.grade_rq3_v2_candidate import grade_candidate

    load(instance, expected)
    root = baseline.ROOT / instance
    out = root / "mid_control"
    patch = out / "candidate.diff"
    checksum = baseline.digest(patch.read_bytes())
    if checksum != baseline.read(out / "suffix_receipt.json")["candidate_sha256"]:
        raise ValueError("Matched control candidate changed")
    previous = baseline.read(root / "offline_grade.json")
    if previous["candidate_sha256"] == checksum:
        result = previous | {"grade_reused_for_identical_candidate": True}
    else:
        [task] = [
            row for row in baseline.read(baseline.COHORT)["tasks"] if row["instance_id"] == instance
        ]
        task = task | {"image": f"{baseline.REPOSITORY}@{task['image_digest']}"}
        entries = baseline.read(baseline.VERIFIERS)["entries"][instance]
        result = grade_candidate(
            task,
            Path("artifacts/private/rq3_v2/cohort_verifiers") / instance,
            {k: v["sha256"] for k, v in entries.items()},
            patch,
            checksum,
            out / "grade",
        ) | {"grade_reused_for_identical_candidate": False}
    baseline.write_json(out / "offline_grade.json", result)


def run_wsl(mode: str, instance: str, expected: str, log: Path) -> None:
    with log.open("xb") as output:
        subprocess.run(
            [
                "wsl.exe",
                "-d",
                baseline.DISTRO,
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
                "scripts.run_rq3_v2_midpoint_control",
                f"--{mode}",
                instance,
                "--expected",
                expected,
            ],
            check=True,
            timeout=1500,
            stdout=output,
            stderr=subprocess.STDOUT,
        )


def execute(instance: str, expected: str) -> dict:
    manifest = load(instance, expected)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", baseline.PORT))
    out = baseline.ROOT / instance / "mid_control"
    out.mkdir(exist_ok=False)
    server = out / "server"
    log = server / f"{baseline.MODEL_KEY}.requests.jsonl"
    result = {"status": "UNSCORED_MIDPOINT_CONTROL"}
    try:
        config = load_yaml("configs/models.yaml")["local_models"][baseline.MODEL_KEY]
        if config["model_id"] != baseline.MODEL or config["revision"] != baseline.REVISION:
            raise ValueError("Matched midpoint server does not match the frozen model")
        model = resolve_model_source(
            baseline.MODEL_KEY,
            config,
            baseline.read(Path("artifacts/local_models.json")),
            baseline.read(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=Path.cwd(),
                distribution=baseline.DISTRO,
                model_key=baseline.MODEL_KEY,
                served_model_name=baseline.MODEL,
                model_snapshot=model,
                port=baseline.PORT,
                context_tokens=baseline.CONTEXT,
                stack=stack,
                server_root=server,
                record_token_uncertainty=True,
            )
            try:
                runtime._wait_for_model(
                    f"http://127.0.0.1:{baseline.PORT}/v1",
                    baseline.MODEL,
                    process,
                    360,
                )
                run_wsl("worker", instance, expected, out / "worker.log")
            finally:
                runtime._stop_server(process, pid, baseline.DISTRO, baseline.MODEL_KEY)
        receipt = baseline.read(out / "suffix_receipt.json")
        totals = request_log_usage(log)
        if (
            totals["requests"] != receipt["native_calls"]
            or totals["requests"] > manifest["remaining_native_calls"]
        ):
            raise ValueError("Midpoint suffix usage differs from the frozen native request ledger")
        [task] = [
            row for row in baseline.read(baseline.COHORT)["tasks"] if row["instance_id"] == instance
        ]
        raw = baseline.read(out / "trajectory.json")["messages"][
            receipt["preserved_prefix_messages"] :
        ]
        adapter = MiniSweAgentAdapter(
            AdapterContext(
                run_id=f"{instance}-mid-control",
                task_id=instance,
                repository=task["repo"],
                agent_id="mini_swe_agent",
                model_id=baseline.MODEL,
                provider="local_transformers",
                seed=baseline.read(baseline.FROZEN)["seed"],
            )
        )
        if totals["requests"]:
            events = adapter.normalize_messages(recover_format_rejections(raw))
            verify_native_receipts(events, log, totals["requests"])
        run_wsl("grade", instance, expected, out / "grade.log")
        result.update(
            status="SCORED_MIDPOINT_CONTROL",
            suffix_receipt=receipt,
            resolved=baseline.read(out / "offline_grade.json")["resolved"],
        )
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    if log.is_file():
        result["server_usage"] = request_log_usage(log)
    baseline.write_json(out / "acceptance.json", result | {"freeze_sha256": expected})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", metavar="INSTANCE")
    mode.add_argument("--execute", metavar="INSTANCE")
    mode.add_argument("--worker", metavar="INSTANCE")
    mode.add_argument("--grade", metavar="INSTANCE")
    cli.add_argument("--expected")
    args = cli.parse_args()
    if args.freeze:
        print(freeze(args.freeze))
    elif args.worker:
        worker(args.worker, args.expected)
    elif args.grade:
        grade(args.grade, args.expected)
    else:
        result = execute(args.execute, args.expected)
        print(result["status"])
        raise SystemExit(int(result["status"] != "SCORED_MIDPOINT_CONTROL"))
