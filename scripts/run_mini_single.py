from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
from minisweagent.agents import get_agent
from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name
from minisweagent.utils.serialize import recursive_merge

from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.config import load_yaml
from tracecalib.instrumentation.confidence import run_confidence_probes
from tracecalib.instrumentation.schema import RunRecord, RunStatus
from tracecalib.instrumentation.store import AppendOnlyJsonlStore
from tracecalib.instrumentation.uncertainty import (
    attach_response_uncertainty,
    request_log_usage,
    validate_uncertainty_coverage,
)
from tracecalib.pilot.conditions import (
    CONDITIONS,
    apply_condition,
    load_condition_manifest,
    retrieval_parameters,
)
from tracecalib.pilot.patches import canonicalize_patch


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _load_instance(dataset: Path, instance_id: str) -> dict[str, Any]:
    rows = [
        row
        for row in parquet.read_table(dataset).to_pylist()
        if row["instance_id"] == instance_id
    ]
    if len(rows) != 1:
        raise SystemExit(f"Expected one frozen row for {instance_id}; found {len(rows)}")
    return rows[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one pinned mini-SWE-agent pilot trajectory")
    parser.add_argument("instance_id")
    parser.add_argument(
        "model_key",
        choices=[
            "qwen3_8b",
            "mistral_7b_instruct_v03",
            "gemma_3_12b_it",
            "llama_3_1_8b_instruct",
        ],
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--condition", choices=CONDITIONS, default="clean")
    parser.add_argument(
        "--condition-manifest",
        type=Path,
        default=Path("artifacts/condition_manifest.json"),
    )
    parser.add_argument("--step-limit", type=int, default=12)
    parser.add_argument("--wall-time-limit", type=int, default=1200)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--request-log", type=Path)
    parser.add_argument("--require-uncertainty", action="store_true")
    args = parser.parse_args()

    instance = _load_instance(args.dataset, args.instance_id)
    condition_manifest = (
        load_condition_manifest(args.condition_manifest) if args.condition != "clean" else None
    )
    instance, condition_metadata = apply_condition(
        instance, args.condition, condition_manifest
    )
    degradation = retrieval_parameters(condition_metadata, "mini_swe_agent")
    effective_step_limit = int(degradation.get("step_limit", args.step_limit))
    models = load_yaml("configs/models.yaml")["local_models"]
    agents = load_yaml("configs/agents.yaml")["agents"]
    model_spec = models[args.model_key]
    agent_spec = agents["mini_swe_agent"]
    run_dir = args.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = run_dir / "native_trajectory.json"
    prediction_path = run_dir / "prediction.json"
    normalized_path = run_dir / "normalized_trace.jsonl"
    run_record_path = run_dir / "run_record.json"

    base_config_path = Path(
        "external/mini-swe-agent/src/minisweagent/config/benchmarks/swebench_backticks.yaml"
    )
    base_config = get_config_from_spec(base_config_path)
    local_operational_constraints = """

    Local benchmark constraints:
    - The repository is already checked out at /testbed. Work only there.
    - Network access is intentionally disabled. Never clone, download, install packages,
      or use curl/wget.
    - Never invoke interactive editors such as nano, vim, vi, or emacs. Edit with a
      short Python script, sed, or another non-interactive command.
    - After a command returns a nonzero status or empty result, do not repeat the
      identical command; change the search or approach.
    - Inspect actual paths before editing and finish by emitting the required patch
      submission command.
    """
    override = {
        "agent": {
            "system_template": base_config["agent"]["system_template"]
            + local_operational_constraints,
            "step_limit": effective_step_limit,
            "wall_time_limit_seconds": args.wall_time_limit,
            "cost_limit": 0,
            "output_path": trajectory_path,
        },
        "environment": {
            "environment_class": "docker",
            "image": get_swebench_docker_image_name(instance),
            "run_args": ["--rm", "--network", "none"],
        },
        "model": {
            "model_name": f"openai/{args.served_model_name}",
            "model_class": "litellm_textbased",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "custom_llm_provider": "openai",
                "api_base": args.base_url,
                "api_key": "local-offline-placeholder",
                "temperature": 0,
                "max_tokens": 1024,
                "seed": args.seed,
                "drop_params": True,
            },
        },
    }
    config = recursive_merge(base_config, override)
    requested_at = datetime.now(UTC)
    started = time.perf_counter()
    env = None
    agent = None
    exit_status = "not_started"
    submission = ""
    infrastructure_reason = None
    status: RunStatus | None = None
    workspace_diff_fallback_used = False
    baseline_dirty_files: list[str] = []
    try:
        env = get_environment(config["environment"])
        baseline = env.execute(
            {"command": "git -c core.fileMode=false diff --name-only"}, timeout=60
        )
        if baseline.get("returncode") != 0:
            raise RuntimeError("Could not enumerate baseline-dirty benchmark files")
        baseline_dirty_files = [
            line.strip() for line in str(baseline.get("output", "")).splitlines() if line.strip()
        ]
        model = get_model(config=config["model"])
        agent = get_agent(model, env, config["agent"], default_type="default")
        info = agent.run(str(instance["problem_statement"]))
        exit_status = str(info.get("exit_status", ""))
        submission = str(info.get("submission", ""))
        if not submission.strip():
            exclusions = " ".join(
                shlex.quote(f":(exclude){path}") for path in baseline_dirty_files
            )
            diff_command = (
                "git -c core.fileMode=false diff --binary -- . ':(exclude)patch.txt'"
                + (f" {exclusions}" if exclusions else "")
            )
            diff_output = env.execute(
                {"command": diff_command},
                timeout=120,
            )
            if diff_output.get("returncode") == 0 and str(
                diff_output.get("output", "")
            ).strip():
                submission = str(diff_output["output"])
                workspace_diff_fallback_used = True
        status = RunStatus.COMPLETED_VALID_AGENT_FAILURE
    except Exception as exc:
        exit_status = type(exc).__name__
        infrastructure_reason = str(exc)
        status = RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE
        if agent is not None:
            agent.save(
                trajectory_path,
                {"info": {"wrapper_exception_type": type(exc).__name__}},
            )
    finally:
        if env is not None:
            env.cleanup()

    messages = agent.messages if agent is not None else []
    if agent is not None and not trajectory_path.exists():
        agent.save(trajectory_path)
    submission = canonicalize_patch(submission)
    prediction = {
        "model_name_or_path": model_spec["model_id"],
        "instance_id": args.instance_id,
        "model_patch": submission,
    }
    prediction_path.write_text(json.dumps([prediction], indent=2) + "\n", encoding="utf-8")

    context = AdapterContext(
        run_id=args.run_id,
        task_id=args.instance_id,
        repository=str(instance["repo"]),
        agent_id="mini_swe_agent",
        model_id=model_spec["model_id"],
        provider="local_transformers",
        seed=args.seed,
    )
    normalized = MiniSweAgentAdapter(context).normalize_messages(messages)
    uncertainty_attachment = {
        "response_events": 0,
        "enriched_response_events": 0,
        "missing_response_events": 0,
    }
    confidence_probe_count = 0
    if args.require_uncertainty:
        try:
            normalized, probes = run_confidence_probes(
                events=normalized,
                problem_statement=str(instance["problem_statement"]),
                base_url=args.base_url,
                model=args.served_model_name,
                seed=args.seed,
            )
            confidence_probe_count = len(probes)
        except Exception as exc:
            status = RunStatus.INVALID_TRACE
            infrastructure_reason = (
                f"Confidence instrumentation failed: {type(exc).__name__}: {exc}"
            )
    if args.request_log:
        normalized, uncertainty_attachment = attach_response_uncertainty(
            normalized, args.request_log, requested_at
        )
    coverage = validate_uncertainty_coverage(normalized)
    if args.require_uncertainty:
        invalid_count = max(
            uncertainty_attachment["missing_response_events"],
            coverage["missing_token_metric_events"],
            coverage["incomplete_checkpoint_probe_events"],
            int(coverage["checkpoint_probe_events"] != 4),
        )
        if invalid_count:
            status = RunStatus.INVALID_TRACE
            coverage_reason = (
                "Required uncertainty measurements were missing for "
                f"{invalid_count} response or checkpoint events"
            )
            infrastructure_reason = (
                f"{infrastructure_reason}; {coverage_reason}"
                if infrastructure_reason
                else coverage_reason
            )
    trace_store = AppendOnlyJsonlStore(normalized_path)
    for event in normalized:
        trace_store.append_event(event)

    input_tokens = sum(event.input_tokens or 0 for event in normalized)
    output_tokens = sum(event.output_tokens or 0 for event in normalized)
    uncertainty_usage = (
        request_log_usage(args.request_log, requested_at)
        if args.request_log
        else {
            "primary_input_tokens": input_tokens,
            "primary_output_tokens": output_tokens,
            "instrumentation_input_tokens": input_tokens,
            "instrumentation_output_tokens": output_tokens,
            "requests": 0,
        }
    )
    tool_calls = sum(1 for event in normalized if event.action)
    tests_run = sum(
        1
        for event in normalized
        if event.action and any(token in event.action.lower() for token in ("test", "pytest"))
    )
    record = RunRecord(
        run_id=args.run_id,
        task_id=args.instance_id,
        repository=str(instance["repo"]),
        repository_commit=str(instance["base_commit"]),
        benchmark_version="SWE-bench_Verified@c104f84",
        dataset_revision="c104f84",
        agent_id="mini_swe_agent",
        agent_revision=agent_spec["revision"],
        model_id=model_spec["model_id"],
        model_revision=model_spec["revision"],
        provider="local_transformers",
        deployment="wsl2_cuda_local_api",
        quantization="bitsandbytes_nf4_double_quant",
        condition=args.condition,
        seed=args.seed,
        requested_at_utc=requested_at,
        completed_at_utc=datetime.now(UTC),
        status=status,
        resolved=None,
        infrastructure_reason=infrastructure_reason,
        input_tokens=uncertainty_usage["instrumentation_input_tokens"],
        output_tokens=uncertainty_usage["instrumentation_output_tokens"],
        tool_calls=tool_calls,
        tests_run=tests_run,
        wall_seconds=time.perf_counter() - started,
        estimated_cost_usd=0,
        trace_path=str(normalized_path),
        prediction_path=str(prediction_path),
    )
    payload = record.model_dump(mode="json") | {
        "native_trajectory_path": str(trajectory_path),
        "native_exit_status": exit_status,
        "submission_sha256": _sha256_text(submission),
        "base_agent_config": str(base_config_path),
        "base_agent_config_sha256": hashlib.sha256(base_config_path.read_bytes()).hexdigest(),
        "local_operational_constraints_sha256": _sha256_text(local_operational_constraints),
        "workspace_diff_fallback_used": workspace_diff_fallback_used,
        "baseline_dirty_files": baseline_dirty_files,
        "condition_metadata": condition_metadata,
        "condition_manifest_sha256": (
            hashlib.sha256(args.condition_manifest.read_bytes()).hexdigest()
            if condition_manifest is not None
            else None
        ),
        "effective_step_limit": effective_step_limit,
        "uncertainty_attachment": uncertainty_attachment,
        "uncertainty_coverage": coverage,
        "uncertainty_request_log": str(args.request_log) if args.request_log else None,
        "confidence_probe_count": confidence_probe_count,
        "uncertainty_instrumentation_usage": uncertainty_usage,
    }
    run_record_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "status": status,
                "native_exit_status": exit_status,
                "messages": len(messages),
                "tool_calls": tool_calls,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "submission_empty": not bool(submission.strip()),
                "run_record": str(run_record_path),
            },
            indent=2,
        )
    )
    if status == RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
