from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow.parquet as parquet

from tracecalib.adapters import AdapterContext, AgentlessAdapter
from tracecalib.config import load_yaml
from tracecalib.instrumentation.agentless_context_guard import (
    AgentlessContextGuardExceeded,
    AgentlessStagedContextGuard,
)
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
from tracecalib.pilot.patches import canonicalize_patch, recover_file_paths


def _load_instance(dataset: Path, instance_id: str) -> dict[str, Any]:
    rows = [
        row
        for row in parquet.read_table(dataset).to_pylist()
        if row["instance_id"] == instance_id
    ]
    if len(rows) != 1:
        raise SystemExit(f"Expected one frozen row for {instance_id}; found {len(rows)}")
    return rows[0]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _request_records_since(
    path: Path, captured_after: datetime
) -> list[Mapping[str, Any]]:
    if not path.is_file():
        return []
    rows: list[Mapping[str, Any]] = []
    for row in _read_jsonl(path):
        captured = row.get("captured_at_utc")
        if isinstance(captured, str) and datetime.fromisoformat(captured) < captured_after:
            continue
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one pinned Agentless pilot trajectory")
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
    parser.add_argument("--max-samples", type=int, default=3)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--structure-root", type=Path, default=Path("data/cache/agentless_structures")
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
    degradation = retrieval_parameters(condition_metadata, "agentless")
    structure_path = args.structure_root / f"{args.instance_id}.json"
    if not structure_path.is_file():
        raise SystemExit(f"Missing prepared Agentless structure: {structure_path}")
    models = load_yaml("configs/models.yaml")["local_models"]
    agents = load_yaml("configs/agents.yaml")["agents"]
    model_spec = models[args.model_key]
    agent_spec = agents["agentless"]
    protocol_parameters = agent_spec.get("protocol_parameters") or {}
    effective_top_n = int(
        degradation.get("top_n", protocol_parameters.get("top_n", 3))
    )
    effective_context_window = int(
        degradation.get(
            "context_window", protocol_parameters.get("context_window", 5)
        )
    )
    run_dir = args.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    localization_dir = run_dir / "localization"
    repair_dir = run_dir / "repair"
    localization_dir.mkdir(exist_ok=True)
    repair_dir.mkdir(exist_ok=True)
    (localization_dir / "localization_logs").mkdir(exist_ok=True)
    (repair_dir / "repair_logs").mkdir(exist_ok=True)
    loc_output = localization_dir / "loc_outputs.jsonl"
    repair_raw = repair_dir / "output.jsonl"
    selected_loc = localization_dir / "selected_loc.jsonl"
    processed_paths = [
        repair_dir / f"output_{index}_processed.jsonl"
        for index in range(args.max_samples)
    ]
    for output in (loc_output, selected_loc, repair_raw, *processed_paths):
        if output.exists():
            raise SystemExit(f"Refusing to overwrite append-only upstream output: {output}")

    os.environ["PROJECT_FILE_LOC"] = str(args.structure_root.resolve())
    os.environ["OPENAI_BASE_URL"] = args.base_url
    os.environ["OPENAI_API_KEY"] = "local-offline-placeholder"
    sys.path.insert(0, str(Path("external/Agentless").resolve()))
    import openai
    import tiktoken
    from agentless.fl import FL as agentless_fl
    from agentless.fl.localize import localize_instance
    from agentless.repair.repair import post_process_repair, process_loc
    from agentless.util import model as agentless_model
    from agentless.util.preprocess_data import get_full_file_paths_and_classes_and_functions

    prompt_cap = int(protocol_parameters["localization_prompt_token_cap_tiktoken"])
    request_timeout = float(protocol_parameters["local_request_timeout_seconds"])
    request_retries = int(protocol_parameters["local_request_max_retries"])
    # Disable upstream's silent file-dropping precheck inside this wrapper process.
    # Amendment 04 must observe the actual constructed request and either transmit
    # it at <=12,000 tokens or stop it before transmission at >12,000 tokens.
    agentless_fl.MAX_CONTEXT_LENGTH = sys.maxsize
    context_guard = AgentlessStagedContextGuard(
        cap=prompt_cap,
        log_path=run_dir / "agentless_context_guard.jsonl",
        encoding=tiktoken.get_encoding("cl100k_base"),
    )

    def bounded_local_request(config: dict[str, Any], logger: Any) -> Any:
        logger.info(
            "Creating bounded local API request (timeout=%ss, SDK retries=%s)",
            request_timeout,
            request_retries,
        )
        def send(request_config: dict[str, Any]) -> Any:
            client = openai.OpenAI(
                base_url=args.base_url,
                timeout=request_timeout,
                max_retries=request_retries,
            )
            return client.chat.completions.create(**request_config)

        return context_guard.request(config, send)

    # Agentless imports this function into its model module. Patch only the wrapper
    # process; the pinned upstream checkout remains unchanged.
    agentless_model.request_chatgpt_engine = bounded_local_request

    model_name = args.served_model_name
    requested_at = datetime.now(UTC)
    started = time.perf_counter()
    infrastructure_reason = None
    status = RunStatus.COMPLETED_VALID_AGENT_FAILURE
    localization: dict[str, Any] = {}
    repair: dict[str, Any] = {}
    patch = ""
    try:
        loc_args = SimpleNamespace(
            output_folder=str(localization_dir),
            output_file=str(loc_output),
            target_id=args.instance_id,
            file_level=True,
            related_level=False,
            fine_grain_line_level=False,
            top_n=effective_top_n,
            temperature=0.0,
            num_samples=1,
            compress=True,
            compress_assign=True,
            compress_assign_total_lines=30,
            compress_assign_prefix_lines=10,
            compress_assign_suffix_lines=10,
            add_space=False,
            no_line_number=False,
            sticky_scroll=False,
            related_level_separate_file=False,
            context_window=effective_context_window,
            keep_old_order=False,
            direct_edit_loc=False,
            mock=False,
            model=model_name,
            backend="openai",
        )
        # Execute and persist the ordinary file-level localization first. This
        # makes the actual model-selected file set available before any guarded
        # context-bearing call is constructed.
        localize_instance(instance, loc_args, [instance], None, set())
        localization_rows = _read_jsonl(loc_output) if loc_output.is_file() else []
        localization = (
            localization_rows[-1]
            if localization_rows
            else {"found_files": [], "wrapper_empty_localization": True}
        )
        if not localization.get("found_files"):
            structure = json.loads(structure_path.read_text(encoding="utf-8"))["structure"]
            known_files = [
                item[0] for item in get_full_file_paths_and_classes_and_functions(structure)[0]
            ]
            raw_response = str(localization.get("file_traj", {}).get("response", ""))
            recovered_files = recover_file_paths(raw_response, known_files)
            if recovered_files:
                recovery_input = localization | {
                    "found_files": recovered_files,
                    "wrapper_file_path_recovery": True,
                }
                localization = recovery_input
        context_guard.complete_stage1(
            [str(path) for path in localization.get("found_files", [])]
        )
        if localization.get("found_files"):
            loc_args.file_level = False
            loc_args.related_level = True
            loc_args.fine_grain_line_level = True
            localize_instance(instance, loc_args, [instance], [localization], set())
            localization = _read_jsonl(loc_output)[-1] | {
                "wrapper_file_path_recovery": bool(
                    localization.get("wrapper_file_path_recovery", False)
                )
            }
        selected_loc.write_text(json.dumps(localization) + "\n", encoding="utf-8")

        repair_args = SimpleNamespace(
            output_folder=str(repair_dir),
            output_file=str(repair_raw),
            loc_file=str(selected_loc),
            target_id=args.instance_id,
            top_n=effective_top_n,
            context_window=effective_context_window,
            loc_interval=True,
            fine_grain_loc_only=False,
            add_space=False,
            diff_format=True,
            str_replace_format=False,
            sticky_scroll=False,
            cot=True,
            model=model_name,
            backend="openai",
            max_samples=args.max_samples,
            skip_greedy=False,
            mock=False,
        )
        if localization.get("found_files"):
            process_loc(localization, repair_args, [instance], [])
            repair = _read_jsonl(repair_raw)[0]
            repair_args.raw_output_file = str(repair_raw)
            for index, processed_path in enumerate(processed_paths):
                repair_args.output_file = str(processed_path)
                repair_args.select_id = index
                post_process_repair(repair_args)
                processed = _read_jsonl(processed_path)[0]
                candidate = str(processed.get("model_patch", ""))
                if candidate and not patch:
                    patch = candidate
    except AgentlessContextGuardExceeded as exc:
        infrastructure_reason = f"{type(exc).__name__}: {exc}"
        status = RunStatus.PROTOCOL_EXCLUSION
    except Exception as exc:
        infrastructure_reason = f"{type(exc).__name__}: {exc}"
        status = RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE

    native_path = run_dir / "native_trajectory.json"
    native = {"localization": localization, "repair": repair}
    native_path.write_text(json.dumps(native, indent=2) + "\n", encoding="utf-8")
    prediction_path = run_dir / "prediction.json"
    patch = canonicalize_patch(patch)
    prediction = {
        "model_name_or_path": model_spec["model_id"],
        "instance_id": args.instance_id,
        "model_patch": patch,
    }
    prediction_path.write_text(json.dumps([prediction], indent=2) + "\n", encoding="utf-8")

    context = AdapterContext(
        run_id=args.run_id,
        task_id=args.instance_id,
        repository=str(instance["repo"]),
        agent_id="agentless",
        model_id=model_spec["model_id"],
        provider="local_transformers",
        seed=args.seed,
    )
    adapter = AgentlessAdapter(context)
    normalized = adapter.normalize_pipeline(localization, repair)
    request_log_fallback_used = False
    if not normalized and args.request_log:
        normalized = adapter.normalize_request_records(
            _request_records_since(args.request_log, requested_at)
        )
        request_log_fallback_used = bool(normalized)
    uncertainty_attachment = {
        "response_events": 0,
        "enriched_response_events": 0,
        "missing_response_events": 0,
    }
    confidence_probe_count = 0
    if args.require_uncertainty and status != RunStatus.PROTOCOL_EXCLUSION:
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
    if args.require_uncertainty and status != RunStatus.PROTOCOL_EXCLUSION:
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
    normalized_path = run_dir / "normalized_trace.jsonl"
    store = AppendOnlyJsonlStore(normalized_path)
    for event in normalized:
        store.append_event(event)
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

    record = RunRecord(
        run_id=args.run_id,
        task_id=args.instance_id,
        repository=str(instance["repo"]),
        repository_commit=str(instance["base_commit"]),
        benchmark_version="SWE-bench_Verified@c104f84",
        dataset_revision="c104f84",
        agent_id="agentless",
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
        tool_calls=0,
        tests_run=0,
        wall_seconds=time.perf_counter() - started,
        estimated_cost_usd=0,
        trace_path=str(normalized_path),
        prediction_path=str(prediction_path),
    )
    payload = record.model_dump(mode="json") | {
        "native_trajectory_path": str(native_path),
        "submission_sha256": hashlib.sha256(patch.encode()).hexdigest(),
        "normalized_event_count": len(normalized),
        "agentless_structure_path": str(structure_path),
        "max_repair_samples": args.max_samples,
        "agent_protocol_parameters": protocol_parameters,
        "wrapper_file_path_recovery": bool(
            localization.get("wrapper_file_path_recovery", False)
        ),
        "wrapper_empty_localization": bool(
            localization.get("wrapper_empty_localization", False)
        ),
        "request_log_fallback_used": request_log_fallback_used,
        "condition_metadata": condition_metadata,
        "condition_manifest_sha256": (
            hashlib.sha256(args.condition_manifest.read_bytes()).hexdigest()
            if condition_manifest is not None
            else None
        ),
        "effective_top_n": effective_top_n,
        "effective_context_window": effective_context_window,
        "uncertainty_attachment": uncertainty_attachment,
        "uncertainty_coverage": coverage,
        "uncertainty_request_log": str(args.request_log) if args.request_log else None,
        "confidence_probe_count": confidence_probe_count,
        "uncertainty_instrumentation_usage": uncertainty_usage,
        "agentless_context_guard": {
            "amendment": "04",
            "log_path": str(context_guard.log_path),
            "cap_tokens": prompt_cap,
            "semantics": "allow_downstream_when_input_tokens_lte_cap",
            "stage1_completed": context_guard.stage1_completed,
            "selected_files": list(context_guard.selected_files),
            "accounting": context_guard.accounting,
            "technical_exclusion": status == RunStatus.PROTOCOL_EXCLUSION,
            "counts_as_agent_failure": False,
        },
    }
    run_record_path = run_dir / "run_record.json"
    run_record_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "status": status,
                "normalized_events": len(normalized),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "localized_files": len(localization.get("found_files", [])),
                "submission_empty": not bool(patch.strip()),
                "run_record": str(run_record_path),
            },
            indent=2,
        )
    )
    if status in {
        RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE,
        RunStatus.PROTOCOL_EXCLUSION,
    }:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
