"""Exercise paired native Mini-SWE restores with scripted responses and Docker actions."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import minisweagent
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
from preflight_rq3_pro_v2_checkpoint import (
    BASE,
    DOCKER_EXECUTABLE,
    IMAGE,
    PREPARE,
    READ,
    docker,
    start_isolated,
)

from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.control.rq3 import ResourceUsage
from tracecalib.control.rq3_action_recovery import ActionReply, admit_action
from tracecalib.control.rq3_mini_checkpoint import MiniSweCheckpoint
from tracecalib.providers.chat_messages import mistral_alternating_messages

TEST = "test -s .tracecalib_checkpoint_probe"
GATE_BUDGET = ResourceUsage(input_tokens=300, output_tokens=1024, tests=1, wall_seconds=30)
REQUEST_RESERVATION = ResourceUsage(input_tokens=150, output_tokens=512, wall_seconds=1)
ACTION_TIMEOUT = 10


class ProbeEnvironment(DockerEnvironment):
    """Use the native Mini-SWE dispatch method on a verified sandbox owned by ExitStack."""

    def __init__(self, cid: str, image: str, cwd: str):
        self.container_id = cid
        self.config = DockerEnvironmentConfig(
            image=image, cwd=cwd, timeout=ACTION_TIMEOUT, executable=DOCKER_EXECUTABLE
        )
        self.dispatched = []

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        self.dispatched.append(action["command"])
        return super().execute(action, cwd, timeout=timeout)

    def cleanup(self) -> None:
        pass


class ScriptedModel:
    """No provider client. The only response used by native step prepares scratch state."""

    def query(self, messages: list[dict]) -> dict:
        return self.message(PREPARE)

    @staticmethod
    def message(command: str) -> dict:
        return {
            "role": "assistant",
            "content": f"```mswea_bash_command\n{command}\n```",
            "extra": {
                "actions": [{"command": command}],
                "response": {"usage": {"prompt_tokens": 120, "completion_tokens": 40}},
            },
        }

    def get_template_vars(self) -> dict:
        return {}

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict,
    ) -> list[dict]:
        return [
            {"role": "user", "content": json.dumps(output, sort_keys=True)}
            for output in outputs
        ]


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prefix_signatures(agent: DefaultAgent, adapter: MiniSweAgentAdapter) -> tuple[str, str]:
    request, _ = mistral_alternating_messages(agent.messages)
    normalized = [
        event.model_dump(mode="json", exclude={"timestamp_utc"})
        for event in adapter.normalize_messages(agent.messages)
    ]
    return digest(request), digest(normalized)


def run_branch(agent: DefaultAgent, baseline: ResourceUsage, output_cap: int) -> dict:
    budget = replace(GATE_BUDGET, output_tokens=output_cap)
    actions_before = len(agent.env.dispatched)
    query_count = 0

    def reply(notice: str | None, limit: int) -> ActionReply:
        nonlocal query_count
        if limit != 512 or (notice is None) != (query_count == 0):
            raise RuntimeError("Format retry did not follow the same bounded request contract")
        query_count += 1
        agent.n_calls += 1
        message = ScriptedModel.message(TEST)["content"] if notice else "Missing action fence"
        return ActionReply(message, "stop", ResourceUsage(input_tokens=120, output_tokens=40))

    admission = admit_action(budget, lambda _: REQUEST_RESERVATION, reply)
    usage = admission.usage
    receipt = None
    if admission.command is not None:
        if (
            admission.command != TEST or budget.tests != 1
            or usage.wall_seconds + ACTION_TIMEOUT > budget.wall_seconds
        ):
            raise RuntimeError("Scripted action did not fit the probe's test and wall limits")
        started = time.perf_counter()
        [observation] = agent.execute_actions(ScriptedModel.message(admission.command))
        elapsed = time.perf_counter() - started
        receipt = json.loads(observation["content"])
        if receipt["returncode"] != 0 or elapsed > ACTION_TIMEOUT:
            raise RuntimeError("The scratch public-test command failed its bounded execution")
        usage = replace(usage, tests=1, wall_seconds=usage.wall_seconds + elapsed)

    added = ResourceUsage(**{
        name: amount + getattr(baseline, name) for name, amount in asdict(usage).items()
    }).added_over(baseline)
    if (
        abs(added.wall_seconds - usage.wall_seconds) > 1e-9
        or added.input_tokens != usage.input_tokens or added.output_tokens != usage.output_tokens
        or added.tests != usage.tests
        or len(agent.env.dispatched) - actions_before != usage.tests
    ):
        raise RuntimeError("Restored baseline and cumulative resource accounting disagree")
    return {
        "output_token_cap": output_cap,
        "admission": admission.status,
        "attempts": [asdict(attempt) for attempt in admission.attempts],
        "extra_native_call_count": query_count,
        "added_primary_usage": {
            name: amount for name, amount in asdict(usage).items()
            if name not in {"local_cpu_seconds", "local_gpu_seconds"}
        },
        "action_exit_code": receipt["returncode"] if receipt else None,
    }


def probe(scope: dict) -> dict:
    fixture = scope["feasibility_fixture"]
    image = fixture["image"]
    if (
        scope["status"] != "SCOPE_APPROVED_PREFLIGHT_ONLY"
        or not fixture["exclude_from_study_cohort"] or not re.fullmatch(IMAGE, image)
    ):
        raise ValueError("Expected the approved, excluded fixture and immutable V2 image")

    with ExitStack() as stack:
        source = start_isolated(stack, image)
        cwd, sha = docker("exec", source, "/bin/bash", "-c", BASE).splitlines()
        if sha != fixture["base_commit"]:
            raise RuntimeError("Fixture base SHA changed")

        def new_agent(cid: str, image_id: str) -> DefaultAgent:
            return DefaultAgent(
                ScriptedModel(), ProbeEnvironment(cid, image_id, cwd),
                system_template="TraceCalib paired runtime preflight",
                instance_template="{{task}}",
                step_limit=10, wall_time_limit_seconds=120,
            )

        seed = new_agent(source, image)
        seed.extra_template_vars["task"] = "Prepare isolated scratch state"
        seed.add_messages(
            {"role": "system", "content": seed._render_template(seed.config.system_template)},
            {"role": "user", "content": seed._render_template(seed.config.instance_template)},
        )
        started = time.perf_counter()
        seed.step()
        baseline = ResourceUsage(
            input_tokens=120, output_tokens=40, wall_seconds=time.perf_counter() - started
        )
        seed.n_consecutive_format_errors = 1  # Verify preservation of a nonzero counter.
        snapshot = docker("commit", source, timeout=180)
        stack.callback(docker, "image", "rm", snapshot)
        checkpoint = MiniSweCheckpoint.capture(seed, image_id=snapshot, usage=baseline)
        fs_state = docker("exec", "-w", cwd, source, "/bin/bash", "-c", READ)
        adapter = MiniSweAgentAdapter(AdapterContext(
            run_id="rq3-v2-scripted-prefix", task_id=fixture["instance_id"],
            repository=fixture["repo"], agent_id="mini_swe_agent", model_id="scripted-fixture",
            provider="none", seed=0,
        ))
        signatures = prefix_signatures(seed, adapter)
        expected = {0: ("BUDGET_EXHAUSTED", 0, 0), 512: ("BUDGET_EXHAUSTED", 1, 0),
                    1024: ("ACCEPTED", 2, 1)}
        rows = []
        for cap, disposition in expected.items():
            for arm in ("left", "right"):
                with ExitStack() as branch_stack:
                    cid = start_isolated(branch_stack, snapshot)
                    state = docker("exec", "-w", cwd, cid, "/bin/bash", "-c", READ)
                    branch = new_agent(cid, snapshot)
                    branch_image = docker("inspect", "--format", "{{.Image}}", cid)
                    usage = checkpoint.restore(branch, image_id=branch_image)
                    if (
                        usage != baseline or state != fs_state
                        or prefix_signatures(branch, adapter) != signatures
                        or (branch.n_calls, branch.n_consecutive_format_errors) != (1, 1)
                        or branch.extra_template_vars != seed.extra_template_vars
                    ):
                        raise RuntimeError("A restored branch differs from the shared prefix")
                    result = run_branch(branch, usage, cap)
                    actual = (result["admission"], branch.n_calls - seed.n_calls,
                              result["added_primary_usage"]["tests"])
                    if actual != disposition:
                        raise RuntimeError("Unexpected paired budget fixture disposition")
                    rows.append({"arm": arm, **result})
                    branch.messages[2]["extra"]["actions"][0]["command"] = "branch-local mutation"
                    if prefix_signatures(seed, adapter) != signatures:
                        raise RuntimeError("A branch modified the shared message prefix")

    return {
        "status": "PASS_SCRIPTED_PAIRED_RUNTIME",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "image": image,
        "docker_client_executable": Path(DOCKER_EXECUTABLE).name,
        "docker_server_version": docker("version", "--format", "{{.Server.Version}}"),
        "mini_swe_version": minisweagent.__version__,
        "mini_swe_source_sha256": {
            component.__name__: hashlib.sha256(
                Path(inspect.getfile(component)).read_bytes()
            ).hexdigest()
            for component in (DefaultAgent, DockerEnvironment)
        },
        "checkpoint_sha256": checkpoint.sha256,
        "mistral_message_prefix_sha256": signatures[0],
        "normalized_trace_prefix_sha256": signatures[1],
        "normalization_clock_excluded_from_signature": True,
        "fixture_branches": rows,
        "real_inference_calls": 0,
        "study_cells": 0,
        "scope": "Scripted usage receipts with actual Docker dispatch and timing",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("audit output already exists")
    result = probe(json.loads(args.scope.read_text(encoding="utf-8")))
    with args.out.open("x", encoding="utf-8") as receipt:
        receipt.write(json.dumps(result, indent=2) + "\n")
    print(result["status"])


if __name__ == "__main__":
    main()
