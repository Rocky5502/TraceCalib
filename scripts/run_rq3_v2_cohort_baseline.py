"""Capture and grade one governed, resumable RQ3 V2 cohort baseline."""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import httpx

from scripts import run_scientific_pilot as runtime
from scripts.cache_rq3_v2_prompts import git_blob
from scripts.preflight_rq3_pro_v2_checkpoint import BASE, docker
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_pro_v2_live_pair import DISTRO, write_json
from scripts.run_rq3_v2_native_baseline import (
    CONFIG,
    CONSTRAINTS,
    CONTEXT,
    MODEL,
    MODEL_KEY,
    PORT,
    REVISION,
    digest,
    now,
)
from scripts.score_rq3_v2_online_prefix import score
from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.config import load_yaml
from tracecalib.features.prefix import assert_outcome_blind
from tracecalib.instrumentation.confidence import run_confidence_probes
from tracecalib.instrumentation.uncertainty import attach_response_uncertainty, request_log_usage

SOURCE = Path("scripts/run_rq3_v2_cohort_baseline.py")
COHORT = Path("artifacts/protocol_amendments/rq3-pro-v2-cohort-v1.json")
APPROVAL = Path("artifacts/protocol_amendments/rq3-v2-split-checkpoint-approved.json")
VERIFIERS = Path("artifacts/audits/rq3_v2_cohort_verifier_cache.json")
PROMPTS = Path("artifacts/audits/rq3_v2_agent_prompt_cache.json")
FROZEN = Path("artifacts/protocol_amendments/rq3-v2-study-baseline-v1.json")
ROOT = Path("artifacts/private/rq3_v2/study_baselines_v1")
CAPTURE = Path("artifacts/audits/rq3_v2_first_cohort_image_wsl.json")
TERMINAL_GATE = Path("artifacts/audits/rq3_v2_terminal_pair_v1.json")
REPOSITORY = "ghcr.io/scaleapi/swe-bench_pro-v2"
SUPPORTED_EXITS = {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"}
PUBLIC_TEST = re.compile(
    r"(?:^|[;&|\n]\s*)(?:[\w./-]+\s+)*\b(?:pytest|unittest|ansible-test|tox|nox)\b"
)
INPUTS = (
    SOURCE,
    COHORT,
    APPROVAL,
    VERIFIERS,
    PROMPTS,
    CAPTURE,
    TERMINAL_GATE,
    CONFIG,
    Path("scripts/grade_rq3_v2_candidate.py"),
    Path("scripts/run_rq3_v2_native_baseline.py"),
    Path("scripts/score_rq3_v2_online_prefix.py"),
    Path("scripts/serve_local_openai.py"),
    Path("src/tracecalib/control/rq3_mini_checkpoint.py"),
    Path("src/tracecalib/adapters/rq3_v2_native.py"),
    Path("src/tracecalib/instrumentation/confidence.py"),
    Path("artifacts/frozen/rq3_policy_calibration.966.resource-amended.json"),
    Path("artifacts/frozen/rq1_models.966.json"),
    Path("artifacts/analysis/rq2_stage_model_v1/rq2_stage_model_lock.json"),
    Path("configs/models.yaml"),
)


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def capture_at_half(native_calls: int, midpoint: int, last_role: str) -> bool:
    return native_calls == midpoint and last_role in {"user", "tool"}


def freeze() -> str:
    cohort, approval = read(COHORT), read(APPROVAL)
    cohort_sha = digest(COHORT.read_bytes())
    if approval["status"] != "APPROVED_SPLIT_CHECKPOINT" or approval["cohort_sha256"] != cohort_sha:
        raise ValueError("Missing exact split-checkpoint authorization")
    if any(read(path)["cohort_sha256"] != cohort_sha for path in (VERIFIERS, PROMPTS, CAPTURE)):
        raise ValueError("A cohort cache differs from its frozen scope")
    if (
        len(cohort["tasks"]) != 36
        or read(VERIFIERS)["asset_count"] != 180
        or read(TERMINAL_GATE)["status"] != "PASS_EXCLUDED_TERMINAL_PAIRED_CONTINUATION"
    ):
        raise ValueError("A required launch sentinel failed")
    write_json(
        FROZEN,
        {
            "status": "FROZEN_COHORT_BASELINE_AND_CHECKPOINT_CAPTURE",
            "frozen_at_utc": now(),
            "model": MODEL,
            "revision": REVISION,
            "seed": 20260825,
            "native_step_limit": 12,
            "midpoint_completed_calls": 6,
            "native_wall_cap_seconds": 1200,
            "native_max_tokens": 1024,
            "samples_per_probe": 4,
            "public_test_command_pattern": PUBLIC_TEST.pattern,
            "checkpoint_rule": (
                "After the sixth settled native call and its observation or format feedback. "
                "No midpoint when the baseline terminates before or on this boundary."
            ),
            "fixed_retry_remaining_budget": (
                "At half, both arms retain six native requests and remaining native wall budget. "
                "Record additional 0/512/1024 completion-token reservation and actual "
                "intervention usage separately with the same rules for both arms. "
                "An intervention cannot replace or add native baseline quota."
            ),
            "patch_rule": (
                "Use native submission if provided. Otherwise use the clean-base tracked "
                "binary workspace diff, excluding patch.txt."
            ),
            "eligible_slots": (
                "Always continue at added budget zero. "
                "Interventions require their scoped execution freeze."
            ),
            "task_order": [task["instance_id"] for task in cohort["tasks"]],
            "input_sha256": {path.as_posix(): digest(path.read_bytes()) for path in INPUTS},
        },
    )
    return digest(FROZEN.read_bytes())


def exact_inputs(instance: str, expected: str) -> tuple[dict, dict, Path]:
    if digest(FROZEN.read_bytes()) != expected:
        raise ValueError("Expected the exact baseline freeze")
    frozen = read(FROZEN)
    if any(digest(Path(path).read_bytes()) != sha for path, sha in frozen["input_sha256"].items()):
        raise ValueError("A frozen baseline input changed")
    [task] = [row for row in read(COHORT)["tasks"] if row["instance_id"] == instance]
    [prompt] = [row for row in read(PROMPTS)["entries"] if row["instance_id"] == instance]
    path = Path("artifacts/private/rq3_v2/agent_prompts") / f"{instance}.md"
    body = path.read_bytes()
    if git_blob(body) != prompt["git_blob"] or digest(body) != prompt["sha256"]:
        raise ValueError("Cached issue prompt differs from the frozen bytes")
    return frozen, task, path


def launch_capsule(stack: ExitStack, image: str, wall_cap: int) -> str:
    name = "tracecalib-rq3-v2-study-" + uuid4().hex
    stack.callback(docker, "container", "rm", "-f", name, check=False)
    cid = docker(
        "run",
        "-d",
        "--pull=never",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--name",
        name,
        "--entrypoint=/bin/bash",
        image,
        "-c",
        f"exec sleep {wall_cap + 300}",
    )
    if (
        docker(
            "inspect",
            "--format",
            "{{.HostConfig.NetworkMode}} {{len .Mounts}} {{.HostConfig.Privileged}}",
            cid,
        )
        != "none 0 false"
    ):
        raise RuntimeError("Agent capsule isolation failed")
    return cid


def worker(instance: str, expected: str) -> None:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model

    from scripts.preflight_rq3_pro_v2_paired_runtime import ProbeEnvironment

    frozen, task, prompt = exact_inputs(instance, expected)
    out = ROOT / instance
    image = f"{REPOSITORY}@{task['image_digest']}"
    native = out / "native_trajectory.json"

    class CapturingAgent(DefaultAgent):
        def checkpoint(self, label: str) -> None:
            start = time.time()
            elapsed = max(0.0, start - self._start_time)
            snapshot = docker("commit", self.env.container_id, timeout=180)
            write_json(
                out / f"{label}_checkpoint.json",
                {
                    "image_id": snapshot,
                    "messages": self.messages,
                    "cwd": cwd,
                    "n_calls": self.n_calls,
                    "cost": self.cost,
                    "n_consecutive_format_errors": self.n_consecutive_format_errors,
                    "agent_config": self.config.model_dump(mode="json", exclude={"output_path"}),
                    "extra_template_vars": self.extra_template_vars,
                    "elapsed_seconds": elapsed,
                    "dispatch_count": len(self.env.dispatched),
                    "public_test_commands": sum(
                        bool(PUBLIC_TEST.search(c)) for c in self.env.dispatched
                    ),
                },
            )
            self._start_time += time.time() - start

        def save(self, path, *extra_dicts):
            data = super().save(path, *extra_dicts)
            if (
                self.messages
                and capture_at_half(
                    self.n_calls,
                    frozen["midpoint_completed_calls"],
                    self.messages[-1]["role"],
                )
                and not (out / "half_checkpoint.json").exists()
            ):
                self.checkpoint("half")
            return data

    config = get_config_from_spec(CONFIG)
    with ExitStack() as stack:
        cid = launch_capsule(stack, image, frozen["native_wall_cap_seconds"])
        cwd, base = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        if cwd not in {"/app", "/testbed"} or base != task["base_commit"]:
            raise ValueError("Cohort agent did not start on the pinned clean checkout")
        env = ProbeEnvironment(cid, image, cwd)
        env.config = env.config.model_copy(
            update={"timeout": 60, "env": config["environment"]["env"]}
        )
        model = get_model(
            config={
                **config["model"],
                "model_name": f"openai/{MODEL}",
                "model_class": "litellm_textbased",
                "cost_tracking": "ignore_errors",
                "model_kwargs": {
                    "custom_llm_provider": "openai",
                    "api_base": f"http://127.0.0.1:{PORT}/v1",
                    "api_key": "local-offline-placeholder",
                    "temperature": 0,
                    "num_retries": 0,
                    "max_tokens": frozen["native_max_tokens"],
                    "seed": frozen["seed"],
                    "drop_params": True,
                    "timeout": 120,
                },
            }
        )
        agent = CapturingAgent(
            model,
            env,
            **{
                **config["agent"],
                "system_template": config["agent"]["system_template"] + CONSTRAINTS,
                "instance_template": config["agent"]["instance_template"].replace("/testbed", cwd),
                "step_limit": frozen["native_step_limit"],
                "output_path": native,
                "wall_time_limit_seconds": frozen["native_wall_cap_seconds"],
                "cost_limit": 0,
            },
        )
        final = agent.run(prompt.read_text(encoding="utf-8"))
        if final["exit_status"] not in SUPPORTED_EXITS or agent.messages[-1]["role"] != "exit":
            raise ValueError("Unexpected agent terminal state")
        agent.checkpoint("terminal")
        candidate = final.get("submission", "").encode()
        if not candidate.strip():
            candidate = subprocess.run(
                [
                    "docker",
                    "exec",
                    "-w",
                    cwd,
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
                timeout=60,
                check=True,
            ).stdout
        (out / "candidate.diff").write_bytes(candidate)
        write_json(
            out / "native_receipt.json",
            {
                "exit_status": final["exit_status"],
                "native_calls": agent.n_calls,
                "public_test_commands": sum(bool(PUBLIC_TEST.search(c)) for c in env.dispatched),
                "actions": len(env.dispatched),
                "candidate_sha256": digest(candidate),
                "trajectory_sha256": digest(native.read_bytes()),
                "half_available": (out / "half_checkpoint.json").is_file(),
            },
        )


def grade(instance: str, expected: str) -> None:
    from scripts.grade_rq3_v2_candidate import grade_candidate

    _, task, _ = exact_inputs(instance, expected)
    task = task | {"image": f"{REPOSITORY}@{task['image_digest']}"}
    out = ROOT / instance
    native = read(out / "native_receipt.json")
    entries = read(VERIFIERS)["entries"][instance]
    verdict = grade_candidate(
        task,
        Path("artifacts/private/rq3_v2/cohort_verifiers") / instance,
        {key: row["sha256"] for key, row in entries.items()},
        out / "candidate.diff",
        native["candidate_sha256"],
        out / "offline_verification",
    )
    write_json(out / "offline_grade.json", verdict)


def measure(instance: str, expected: str) -> dict:
    frozen, task, prompt = exact_inputs(instance, expected)
    out = ROOT / instance
    native = read(out / "native_receipt.json")
    path = out / "native_trajectory.json"
    if digest(path.read_bytes()) != native["trajectory_sha256"]:
        raise ValueError("Native trace changed before online measurement")
    events = MiniSweAgentAdapter(
        AdapterContext(
            run_id=f"rq3-v2-{instance}",
            task_id=instance,
            repository=task["repo"],
            agent_id="mini_swe_agent",
            model_id=MODEL,
            provider="local_transformers",
            seed=frozen["seed"],
        )
    ).normalize_messages(recover_format_rejections(read(path)["messages"]))
    log = out / "server" / f"{MODEL_KEY}.requests.jsonl"
    baseline = request_log_usage(log)
    if baseline["requests"] != native["native_calls"]:
        raise ValueError("Native server generation count differs from the checkpoint counter")
    verify_native_receipts(events, log, baseline["requests"])
    assert_outcome_blind(events)
    measured, probes = run_confidence_probes(
        events=events,
        problem_statement=prompt.read_text(encoding="utf-8"),
        model=MODEL,
        base_url=f"http://127.0.0.1:{PORT}/v1",
        seed=frozen["seed"],
        timeout_seconds=120,
    )
    attached, attachment = attach_response_uncertainty(measured, log)
    totals = request_log_usage(log)
    if attachment["missing_response_events"] or totals["requests"] != baseline["requests"] + 4:
        raise ValueError("Incomplete genuine response or checkpoint instrumentation")
    for key in ("input", "output"):
        field = f"primary_{key}_tokens"
        if totals[field] - baseline[field] != sum(getattr(p, f"{key}_tokens") for p in probes):
            raise ValueError("Checkpoint usage failed reconciliation")
    features = score(attached)
    write_json(out / "terminal_features.json", features)
    (out / "measured_trace.jsonl").write_text(
        "".join(event.model_dump_json() + "\n" for event in attached),
        encoding="utf-8",
        newline="\n",
    )
    return {
        "usage_including_probes": totals,
        "baseline_usage": baseline,
        "response_coverage": features["model_response_coverage"],
        "features_sha256": digest((out / "terminal_features.json").read_bytes()),
    }


def wsl(mode: str, instance: str, expected: str) -> None:
    out = ROOT / instance
    with (out / f"{mode}.log").open("xb") as log:
        subprocess.run(
            [
                "wsl.exe",
                "-d",
                DISTRO,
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
                "scripts.run_rq3_v2_cohort_baseline",
                f"--{mode}",
                instance,
                "--expected",
                expected,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1540,
        )


def execute(instance: str, expected: str) -> dict:
    frozen, _, _ = exact_inputs(instance, expected)
    if instance != frozen["task_order"][0]:
        raise ValueError("First bounded launch accepts only the first frozen task")
    availability = read(CAPTURE)
    if (
        availability["instance_id"] != instance
        or availability["status"] != "PASS_CACHED_COHORT_IMAGE_ONLY"
    ):
        raise ValueError("First study task lacks a verified native WSL image")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    out = ROOT / instance
    out.mkdir(parents=True, exist_ok=False)
    result = {"status": "UNSCORED_BASELINE_ATTEMPT"}
    server = out / "server"
    log = server / f"{MODEL_KEY}.requests.jsonl"
    try:
        model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
        if model["model_id"] != MODEL or model["revision"] != REVISION:
            raise ValueError("Unexpected local model revision")
        source = resolve_model_source(
            MODEL_KEY,
            model,
            read(Path("artifacts/local_models.json")),
            read(Path("artifacts/model_access_manifest.json")),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid = runtime._start_server(
                repository=Path.cwd(),
                distribution=DISTRO,
                model_key=MODEL_KEY,
                served_model_name=MODEL,
                model_snapshot=source,
                port=PORT,
                context_tokens=CONTEXT,
                stack=stack,
                server_root=server,
                record_token_uncertainty=True,
                uncertainty_samples=frozen["samples_per_probe"],
            )
            try:
                runtime._wait_for_model(f"http://127.0.0.1:{PORT}/v1", MODEL, process, 360)
                wsl("worker", instance, expected)
                result.update(measure(instance, expected))
            finally:
                runtime._stop_server(process, pid, DISTRO, MODEL_KEY)
        wsl("grade", instance, expected)
        result.update(
            status="SCORED_FROZEN_BASELINE",
            resolved=read(out / "offline_grade.json")["resolved"],
            native=read(out / "native_receipt.json"),
            study_cells=1,
        )
    except (
        KeyError,
        TypeError,
        OSError,
        ValueError,
        RuntimeError,
        httpx.HTTPError,
        subprocess.SubprocessError,
    ) as exc:
        result.update(error=f"{type(exc).__name__}: {exc}", study_cells=0)
    if log.is_file():
        result.setdefault("usage_including_probes", request_log_usage(log))
        result["request_log_sha256"] = digest(log.read_bytes())
    result.update(
        instance_id=instance,
        policy="always_continue",
        added_budget=0,
        freeze_sha256=expected,
        completed_at_utc=now(),
    )
    write_json(out / "acceptance.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="INSTANCE")
    mode.add_argument("--worker", metavar="INSTANCE")
    mode.add_argument("--grade", metavar="INSTANCE")
    cli.add_argument("--expected")
    args = cli.parse_args()
    if args.freeze:
        print(freeze())
    elif args.worker:
        worker(args.worker, args.expected)
    elif args.grade:
        grade(args.grade, args.expected)
    else:
        result = execute(args.execute, args.expected)
        print(result["status"])
        raise SystemExit(int(result["study_cells"] != 1))
