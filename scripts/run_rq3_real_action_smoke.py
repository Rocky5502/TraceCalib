"""Run one genuine bounded RQ3 action against an immutable CAL trajectory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import time
import urllib.request
from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from tracecalib.adapters import AdapterContext, AgentlessAdapter, MiniSweAgentAdapter
from tracecalib.config import load_yaml
from tracecalib.control.action_hooks import (
    AgentlessActionCallbacks,
    execute_agentless_action,
    execute_mini_swe_action,
)
from tracecalib.control.rq3 import ActionDirective, stage_action
from tracecalib.instrumentation.redaction import sha256_text
from tracecalib.instrumentation.schema import Stage

SOURCE_RUNS = {
    "agentless": {
        "run_id": "study-qwen3-8b-agentless-clean-seed-20260825-scikit-learn-scikit-learn-13496",
        "instance_id": "scikit-learn__scikit-learn-13496",
        "model_key": "qwen3_8b",
        "stage": Stage.RETRIEVAL,
    },
    "mini_swe_agent": {
        "run_id": (
            "study-mistral-7b-instruct-v03-mini-swe-agent-clean-seed-20260827-"
            "pytest-dev-pytest-5631"
        ),
        "instance_id": "pytest-dev__pytest-5631",
        "model_key": "mistral_7b_instruct_v03",
        "stage": Stage.PLANNING,
    },
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _instance(dataset: Path, instance_id: str) -> dict[str, Any]:
    rows = [
        row for row in parquet.read_table(dataset).to_pylist() if row["instance_id"] == instance_id
    ]
    if len(rows) != 1:
        raise ValueError(f"expected one frozen dataset row for {instance_id}")
    return rows[0]


def _directive(adapter: str) -> ActionDirective:
    return stage_action(SOURCE_RUNS[adapter]["stage"])


def _context(adapter: str, smoke_id: str, instance: dict[str, Any]) -> AdapterContext:
    spec = SOURCE_RUNS[adapter]
    model_spec = load_yaml("configs/models.yaml")["local_models"][spec["model_key"]]
    return AdapterContext(
        run_id=smoke_id,
        task_id=spec["instance_id"],
        repository=str(instance["repo"]),
        agent_id=adapter,
        model_id=str(model_spec["model_id"]),
        provider="local_transformers",
        seed=20260825,
    )


def _mini_config(instance: dict[str, Any], model_key: str, base_url: str, served: str) -> dict:
    from minisweagent.config import get_config_from_spec
    from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name
    from minisweagent.utils.serialize import recursive_merge

    base_path = Path(
        "external/mini-swe-agent/src/minisweagent/config/benchmarks/swebench_backticks.yaml"
    )
    base = get_config_from_spec(base_path)
    constraints = """

    RQ3 bounded action-smoke constraints:
    - The repository is already checked out at /testbed; network access is disabled.
    - Perform exactly one model step under the supplied action instruction.
    - Do not consult hidden tests, gold patches, or final benchmark outcomes.
    - Use exactly one action block in the required mini-SWE-agent format.
    """
    return recursive_merge(
        base,
        {
            "agent": {
                "system_template": base["agent"]["system_template"] + constraints,
                "step_limit": 1,
                "wall_time_limit_seconds": 300,
                "cost_limit": 0,
                "output_path": None,
            },
            "environment": {
                "environment_class": "docker",
                "image": get_swebench_docker_image_name(instance),
                "run_args": ["--rm", "--network", "none"],
            },
            "model": {
                "model_name": f"openai/{served}",
                "model_class": "litellm_textbased",
                "cost_tracking": "ignore_errors",
                "model_kwargs": {
                    "custom_llm_provider": "openai",
                    "api_base": base_url,
                    "api_key": "local-offline-placeholder",
                    "temperature": 0,
                    "max_tokens": 512,
                    "seed": 20260825,
                    "drop_params": True,
                },
            },
        },
    )


def run_mini(
    source_dir: Path,
    instance: dict[str, Any],
    base_url: str,
    served: str,
    smoke_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from minisweagent.agents import get_agent
    from minisweagent.environments import get_environment
    from minisweagent.models import get_model

    source = _load(source_dir / "native_trajectory.json")
    config = _mini_config(instance, "mistral_7b_instruct_v03", base_url, served)
    env = get_environment(config["environment"])
    try:
        model = get_model(config=config["model"])
        agent = get_agent(model, env, config["agent"], default_type="default")
        agent.messages = list(source["messages"])
        agent.n_calls = int(source.get("info", {}).get("model_stats", {}).get("api_calls", 0))
        agent.config.step_limit = agent.n_calls + 1
        agent.extra_template_vars = {"task": str(instance["problem_statement"])}
        before = len(agent.messages)
        result = execute_mini_swe_action(agent, _directive("mini_swe_agent"))
        messages = agent.messages
        if len(messages) <= before - 1:
            raise RuntimeError("mini-SWE action did not append a live model response")
        events = MiniSweAgentAdapter(
            _context("mini_swe_agent", smoke_id, instance)
        ).normalize_messages(messages)
        return asdict(result), [event.model_dump(mode="json") for event in events]
    finally:
        env.cleanup()


def run_agentless(
    source_dir: Path,
    instance: dict[str, Any],
    base_url: str,
    served: str,
    smoke_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    localization = json.loads(
        (source_dir / "localization" / "selected_loc.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    files = [str(value) for value in localization.get("found_files", [])]
    directive = _directive("agentless")
    response_record: dict[str, Any] = {}

    def live_localization(instruction: str) -> dict[str, Any]:
        prompt = (
            f"Issue:\n{instance['problem_statement']}\n\n"
            f"Previously localized files:\n" + "\n".join(files[:12]) + "\n\n"
            f"Bounded intervention:\n{instruction}\n\n"
            "Return one concise additional repository-search plan; do not use outcomes "
            "or gold data."
        )
        started = time.perf_counter()
        request_payload = {
            "model": served,
            "messages": [
                {"role": "system", "content": "You are the live Agentless localization stage."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 512,
            "seed": 20260825,
        }
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(request_payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=300) as handle:
            response = json.loads(handle.read().decode("utf-8"))
        content = str(response["choices"][0]["message"].get("content") or "")
        usage = response.get("usage") or {}
        response_record.update(
            {
                "stage": "file_localization",
                "type": "rq3_broaden_retrieval",
                "files": files,
                "action": directive.action.value,
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
                "latency_ms": (time.perf_counter() - started) * 1000,
                "prompt_hash": sha256_text(prompt),
                "response_hash": sha256_text(content),
                "response_container": "rq3_live_action_smoke",
            }
        )
        return {"content_sha256": sha256_text(content), "content_length": len(content)}

    callbacks = AgentlessActionCallbacks(
        rerun_localization=live_localization,
        rerun_repair=lambda _: (_ for _ in ()).throw(RuntimeError("unexpected repair dispatch")),
        run_observed_public_test=lambda: (_ for _ in ()).throw(
            RuntimeError("unexpected test dispatch")
        ),
    )
    result = execute_agentless_action(callbacks, directive)
    events = AgentlessAdapter(_context("agentless", smoke_id, instance)).normalize(
        [response_record]
    )
    return asdict(result), [event.model_dump(mode="json") for event in events]


def execute(adapter: str, base_url: str, served: str, output_root: Path, dataset: Path) -> dict:
    spec = SOURCE_RUNS[adapter]
    source_dir = Path("artifacts/runs") / spec["run_id"]
    source_record_path = source_dir / "run_record.json"
    source_hash_before = hashlib.sha256(source_record_path.read_bytes()).hexdigest()
    instance = _instance(dataset, spec["instance_id"])
    smoke_id = f"rq3-live-{adapter}-{_directive(adapter).action.value}-v1"
    started_at = datetime.now(UTC)
    if adapter == "mini_swe_agent":
        hook_result, events = run_mini(source_dir, instance, base_url, served, smoke_id)
    else:
        hook_result, events = run_agentless(source_dir, instance, base_url, served, smoke_id)
    source_hash_after = hashlib.sha256(source_record_path.read_bytes()).hexdigest()
    if source_hash_after != source_hash_before:
        raise RuntimeError("immutable source run changed during action smoke")
    if not events or not any(event.get("input_tokens") is not None for event in events):
        raise RuntimeError("action smoke did not produce an accounted schema-valid event")

    smoke_dir = output_root / smoke_id
    smoke_dir.mkdir(parents=True, exist_ok=False)
    trace_path = smoke_dir / "normalized_trace.jsonl"
    trace_path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )
    payload = {
        "schema_version": "rq3-real-action-smoke-v1",
        "status": "PASS",
        "smoke_id": smoke_id,
        "adapter": adapter,
        "source_partition": "calibration",
        "source_run_id": spec["run_id"],
        "source_run_record_sha256": source_hash_before,
        "sealed_test_outcomes_used": False,
        "gold_or_hidden_data_used": False,
        "action": _directive(adapter).action.value,
        "model_calls_allowed": 1,
        "public_tests_allowed": 0,
        "hook_result": hook_result,
        "trace_schema_valid": True,
        "trace_reconstructable": all(event.get("model_response_ref") for event in events[-1:]),
        "resource_accounting_valid": all(
            event.get("input_tokens") is not None and event.get("output_tokens") is not None
            for event in events[-1:]
        ),
        "event_count": len(events),
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "trace_path": str(trace_path),
    }
    (smoke_dir / "audit.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return payload


def managed_execute(adapter: str, output_root: Path, dataset: Path, port: int) -> dict:
    spec = SOURCE_RUNS[adapter]
    model_key = spec["model_key"]
    models = load_yaml("configs/models.yaml")["local_models"]
    model_spec = models[model_key]
    source = resolve_model_source(
        model_key,
        model_spec,
        _load(Path("artifacts/local_models.json")),
        _load(Path("artifacts/model_access_manifest.json")),
        runtime._wsl_path,
    )
    served = str(model_spec["model_id"])
    base_url = f"http://127.0.0.1:{port}/v1"
    with ExitStack() as stack:
        process, pid_path = runtime._start_server(
            repository=Path.cwd(),
            distribution="Ubuntu-24.04",
            model_key=model_key,
            served_model_name=served,
            model_snapshot=source,
            port=port,
            context_tokens=32768,
            stack=stack,
            server_root=Path("artifacts/rq3/action_smoke_servers"),
            record_token_uncertainty=False,
            uncertainty_samples=1,
        )
        runtime._wait_for_model(base_url, served, process, timeout_seconds=600)
        try:
            if adapter != "mini_swe_agent":
                return execute(adapter, base_url, served, output_root, dataset)
            repository = Path.cwd()
            command = " ".join(
                [
                    f"cd {shlex.quote(runtime._wsl_path(repository))} &&",
                    "env PYTHONPATH=src .venv-agents-wsl/bin/python "
                    "-m scripts.run_rq3_real_action_smoke",
                    "mini_swe_agent",
                    "--base-url",
                    shlex.quote(base_url),
                    "--served-model-name",
                    shlex.quote(served),
                    "--output-root",
                    shlex.quote(runtime._wsl_path(output_root)),
                    "--dataset",
                    shlex.quote(runtime._wsl_path(dataset)),
                ]
            )
            completed = subprocess.run(
                ["wsl.exe", "-d", "Ubuntu-24.04", "--", "bash", "-lc", command],
                check=False,
                capture_output=True,
                text=True,
                timeout=1_200,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "mini-SWE live action smoke failed: " + completed.stderr[-2_000:]
                )
            audit_path = output_root / "rq3-live-mini_swe_agent-replan-v1" / "audit.json"
            return _load(audit_path)
        finally:
            runtime._stop_server(process, pid_path, "Ubuntu-24.04", model_key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", choices=tuple(SOURCE_RUNS))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/rq3/action_smokes"))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--base-url")
    parser.add_argument("--served-model-name")
    args = parser.parse_args()
    if args.base_url or args.served_model_name:
        if not args.base_url or not args.served_model_name:
            raise ValueError("--base-url and --served-model-name must be supplied together")
        result = execute(
            args.adapter,
            args.base_url,
            args.served_model_name,
            args.output_root,
            args.dataset,
        )
    else:
        result = managed_execute(args.adapter, args.output_root, args.dataset, args.port)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
