from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

from tracecalib.config import load_yaml
from tracecalib.pilot.matrix import PilotCell

MODEL_KEYS = ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
AGENTS = ("mini_swe_agent", "agentless")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Write JSON without failing at the legacy Windows MAX_PATH boundary."""
    target = path.resolve()
    if sys.platform == "win32":
        target = Path(f"\\\\?\\{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _is_file(path: Path) -> bool:
    """Check long Windows paths without changing the logical artifact name."""
    target = path.resolve()
    if sys.platform == "win32" and not str(target).startswith("\\\\?\\"):
        target = Path(f"\\\\?\\{target}")
    return target.is_file()


def _runtime() -> ModuleType:
    repository = str(Path(__file__).resolve().parents[1])
    if repository not in sys.path:
        sys.path.insert(0, repository)
    return importlib.import_module("scripts.run_scientific_pilot")


def repository_is_clean(repository: Path) -> bool:
    top_level = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    if top_level.returncode != 0:
        return False
    reported_root = Path(top_level.stdout.strip()).resolve()
    if reported_root != repository.resolve():
        return False
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and not result.stdout.strip()


def validate_execution(plan: dict[str, Any], protocol: dict[str, Any]) -> None:
    cells = list(plan.get("cells") or [])
    run_ids = [str(row.get("run_id")) for row in cells]
    if plan.get("status") != "READY":
        raise ValueError("Full-study plan is not READY")
    if int(plan.get("requested_cells", 0)) != 1440 or len(cells) != 1440:
        raise ValueError("Full-study plan does not contain 1,440 cells")
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Full-study plan contains duplicate run ids")
    if protocol.get("status") != "FROZEN" or protocol.get("candidate_blockers"):
        raise ValueError("Protocol is not cleanly FROZEN")
    if protocol.get("scope", "full") not in {"full", "swebench-core"}:
        raise ValueError("Protocol scope does not authorize SWE-bench execution")
    if plan.get("protocol_blockers"):
        raise ValueError("Full-study plan still records protocol blockers")


def validate_selected_technical_feasibility(cells: list[PilotCell], plan: dict[str, Any]) -> None:
    rows = {str(row["run_id"]): row for row in plan.get("cells") or []}
    blocked = [
        cell.run_id
        for cell in cells
        if rows.get(cell.run_id, {}).get("technical_feasibility")
        == "infeasible_pending_deterministic_replacement"
    ]
    if blocked:
        raise ValueError(
            "Selected cells include frozen context-infeasible rows awaiting deterministic "
            f"replacement: {', '.join(blocked[:5])}"
        )


def resolve_model_source(
    model_key: str,
    model_spec: dict[str, Any],
    cache_manifest: dict[str, Any],
    access_manifest: dict[str, Any],
    to_wsl: Callable[[Path], str],
) -> str:
    model_id = str(model_spec["model_id"])
    revision = str(model_spec["revision"])
    if model_key == "gemma_3_12b_it":
        entry = (access_manifest.get("models") or {}).get(model_id) or {}
        verification = entry.get("verification") or {}
        local_dir = Path(str(entry.get("local_dir") or ""))
        if (
            not entry.get("cached")
            or not entry.get("revision_match")
            or not verification.get("passed")
            or not local_dir.is_dir()
        ):
            raise ValueError("Verified Gemma snapshot is unavailable")
        return to_wsl(local_dir)

    entry = cache_manifest.get(model_id) or {}
    if revision not in entry.get("revisions", []):
        raise ValueError(f"Exact cached revision is unavailable: {model_id}@{revision}")
    suffix = f"/snapshots/{revision}"
    matches = [
        str(path)
        for path in entry.get("snapshot_paths", [])
        if str(path).replace("\\", "/").endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one exact snapshot path for {model_id}@{revision}")
    return matches[0]


def _cell(row: dict[str, Any]) -> PilotCell:
    return PilotCell(
        run_id=str(row["run_id"]),
        instance_id=str(row["instance_id"]),
        agent_id=str(row["agent_id"]),
        model_key=str(row["model_key"]),
        condition=str(row["condition"]),
        seed=int(row["seed"]),
    )


def bounded_validation_batch(
    cells: list[PilotCell],
    structure_root: Path = Path("data/cache/agentless_structures"),
) -> list[PilotCell]:
    """Select one common, Agentless-ready clean task across all six pairs."""
    required_pairs = {(model_key, agent_id) for model_key in MODEL_KEYS for agent_id in AGENTS}
    candidates: dict[str, dict[tuple[str, str], PilotCell]] = {}
    instance_order: list[str] = []
    for cell in cells:
        if cell.condition != "clean" or cell.seed != 20260825:
            continue
        if cell.instance_id not in candidates:
            candidates[cell.instance_id] = {}
            instance_order.append(cell.instance_id)
        candidates[cell.instance_id][(cell.model_key, cell.agent_id)] = cell

    instance_id = next(
        (
            candidate
            for candidate in instance_order
            if set(candidates[candidate]) == required_pairs
            and (structure_root / f"{candidate}.json").is_file()
        ),
        None,
    )
    if instance_id is None:
        raise ValueError(
            "No Agentless-ready clean primary-seed task covers all six local model-agent pairs"
        )
    return [
        candidates[instance_id][(model_key, agent_id)]
        for model_key in MODEL_KEYS
        for agent_id in AGENTS
    ]


def _state(cell: PilotCell, output_root: Path) -> str:
    run_dir = output_root / cell.run_id
    summary_path = run_dir / "evaluation" / "summary.json"
    if summary_path.is_file():
        try:
            summary = _load(summary_path)
        except (OSError, ValueError, json.JSONDecodeError):
            return "partial"
        if summary.get("harness_error") is not True:
            return "evaluated"
    if (run_dir / "run_record.json").is_file() and (run_dir / "prediction.json").is_file():
        return "awaiting_evaluation"
    if run_dir.exists():
        return "partial"
    return "pending"


def _rerunnable_harness_failure(record: dict[str, Any], run_dir: Path) -> bool:
    summary_path = run_dir / "evaluation" / "summary.json"
    if record.get("status") != "infrastructure_failure_rerunnable" or not summary_path.is_file():
        return False
    summary = _load(summary_path)
    attachment = record.get("uncertainty_attachment") or {}
    coverage = record.get("uncertainty_coverage") or {}
    return (
        summary.get("harness_error") is True
        and int(record.get("confidence_probe_count", 0)) == 4
        and int(attachment.get("missing_response_events", -1)) == 0
        and int(coverage.get("missing_token_metric_events", -1)) == 0
        and int(coverage.get("incomplete_checkpoint_probe_events", -1)) == 0
        and bool(record.get("uncertainty_instrumentation_usage"))
        and (run_dir / "prediction.json").is_file()
    )


def _archive_harness_error_summary(run_dir: Path) -> Path | None:
    summary_path = run_dir / "evaluation" / "summary.json"
    if not summary_path.is_file() or _load(summary_path).get("harness_error") is not True:
        return None
    attempts = summary_path.parent / "attempts"
    attempts.mkdir(exist_ok=True)
    destination = attempts / (
        "summary.harness-error."
        + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        + ".json"
    )
    summary_path.rename(destination)
    return destination


def _archive_harness_report(
    repository: Path, model_id: str, cell: PilotCell
) -> Path | None:
    report_root = repository / "artifacts" / "harness_reports"
    report_path = report_root / f"{model_id.replace('/', '__')}.{cell.run_id}.json"
    if not report_path.is_file():
        return None
    attempts = report_root / "attempts"
    attempts.mkdir(exist_ok=True)
    destination = attempts / (
        report_path.stem
        + ".harness-error."
        + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        + report_path.suffix
    )
    report_path.rename(destination)
    return destination


def _write_runtime_status(
    path: Path, cells: list[PilotCell], output_root: Path, failures: list[str]
) -> None:
    states = [_state(cell, output_root) for cell in cells]
    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "cells": len(cells),
        "states": {state: states.count(state) for state in sorted(set(states))},
        "orchestration_failures": failures,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or resume the frozen full local study")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--manage-server", action="store_true")
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--model-key", action="append", choices=MODEL_KEYS)
    parser.add_argument("--agent", action="append", choices=AGENTS)
    parser.add_argument("--max-cells", type=int)
    parser.add_argument(
        "--bounded-validation-batch",
        action="store_true",
        help="Run exactly one clean primary-seed cell for each of the six local model-agent pairs",
    )
    parser.add_argument(
        "--plan", type=Path, default=Path("artifacts/full_study_plan.candidate.json")
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("artifacts/protocol_freeze.candidate.json")
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.json")
    )
    parser.add_argument(
        "--conditions", type=Path, default=Path("artifacts/study_condition_manifest.json")
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--harness-dataset",
        type=Path,
        default=Path("data/cache/full_study_harness_dataset.json"),
    )
    parser.add_argument(
        "--harness-offline-cache",
        type=Path,
        default=Path("data/cache/swebench_raw_file_cache.json"),
    )
    parser.add_argument(
        "--harness-offline-adapter", type=Path, default=Path("compat/swebench_offline")
    )
    parser.add_argument("--harness-python", type=Path, default=Path(".venv-harness-wsl/bin/python"))
    parser.add_argument("--agent-python", type=Path, default=Path(".venv-agents-wsl/bin/python"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--evaluation-timeout", type=int, default=1800)
    parser.add_argument(
        "--events", type=Path, default=Path("artifacts/logs/full_study_events.jsonl")
    )
    parser.add_argument(
        "--status-out", type=Path, default=Path("artifacts/logs/full_study_status.json")
    )
    args = parser.parse_args()

    if args.max_cells is not None and args.max_cells < 1:
        parser.error("--max-cells must be at least 1")
    plan = _load(args.plan)
    protocol = _load(args.protocol)
    all_cells = [_cell(row) for row in plan.get("cells") or []]
    selected = [
        cell
        for cell in all_cells
        if (not args.model_key or cell.model_key in set(args.model_key))
        and (not args.agent or cell.agent_id in set(args.agent))
    ]
    if args.bounded_validation_batch:
        if args.model_key or args.agent:
            parser.error(
                "--bounded-validation-batch cannot be combined with --model-key or --agent"
            )
        selected = bounded_validation_batch(selected)
    if args.max_cells is not None:
        selected = selected[: args.max_cells]
    if not selected:
        raise SystemExit("No full-study cells matched the requested filters")
    states = [_state(cell, args.output_root) for cell in selected]
    print(
        f"Selected {len(selected)} cells: "
        + ", ".join(f"{state}={states.count(state)}" for state in sorted(set(states)))
    )
    if not args.execute:
        print("Plan-only validation complete; no model or harness process was started.")
        return

    try:
        validate_execution(plan, protocol)
        validate_selected_technical_feasibility(selected, plan)
    except ValueError as exc:
        raise SystemExit(f"Execution refused: {exc}") from exc
    runtime = _runtime()
    repository = Path.cwd().resolve()
    if not repository_is_clean(repository):
        raise SystemExit("Execution refused: repository has uncommitted changes")
    inputs = plan.get("inputs") or {}
    for key, path in (
        ("tasks_sha256", args.tasks),
        ("conditions_sha256", args.conditions),
        ("protocol_sha256", args.protocol),
    ):
        if inputs.get(key) != runtime._sha256(path):
            raise SystemExit(f"Execution refused: plan input hash drift for {path}")
    tasks = _load(args.tasks)
    conditions = _load(args.conditions)
    if tasks.get("status") != "FROZEN":
        raise SystemExit("Execution refused: study task manifest is not FROZEN")
    if conditions.get("status") != "HUMAN_VALIDATED_FROZEN":
        raise SystemExit("Execution refused: study condition manifest is not frozen")
    if any(state == "partial" for state in states):
        raise SystemExit("Execution refused: partial cell directories require preservation review")
    if not runtime._wsl_executable_exists(args.harness_python, args.distribution):
        raise SystemExit("Execution refused: missing frozen harness runtime")
    if not runtime._wsl_executable_exists(args.agent_python, args.distribution):
        raise SystemExit("Execution refused: missing frozen agent runtime")
    if not runtime._agent_runtime_ready(repository, args.agent_python, args.distribution):
        raise SystemExit("Execution refused: pinned agent runtime import smoke failed")
    if not (args.harness_offline_adapter / "sitecustomize.py").is_file():
        raise SystemExit("Execution refused: missing offline SWE-bench adapter")
    selected_models = {cell.model_key for cell in selected}
    if len(selected_models) > 1 and not args.manage_server:
        raise SystemExit("Execution refused: multiple models require --manage-server")

    task_ids = {str(row["instance_id"]) for row in tasks["tasks"]}
    runtime._export_harness_dataset(args.dataset, task_ids, args.harness_dataset)
    harness_cache_sha256 = runtime._build_offline_harness_cache(
        repository=repository,
        distribution=args.distribution,
        harness_python=args.harness_python,
        dataset=args.dataset,
        tasks=args.tasks,
        output=args.harness_offline_cache,
    )
    runtime._append_event(
        args.events,
        {
            "event": "full_study_execution_started",
            "selected_cells": len(selected),
            "harness_cache_sha256": harness_cache_sha256,
        },
    )

    models = load_yaml("configs/models.yaml")["local_models"]
    cache_manifest = _load(Path("artifacts/local_models.json"))
    access_manifest = _load(Path("artifacts/model_access_manifest.json"))
    base_url = f"http://127.0.0.1:{args.port}/v1"
    failures: list[str] = []
    for model_key in MODEL_KEYS:
        model_cells = [cell for cell in selected if cell.model_key == model_key]
        if not model_cells:
            continue
        spec = models[model_key]
        served_model_name = str(spec["model_id"])
        model_source = resolve_model_source(
            model_key,
            spec,
            cache_manifest,
            access_manifest,
            runtime._wsl_path,
        )
        if not runtime._wsl_directory_exists(model_source, args.distribution):
            raise SystemExit(f"Execution refused: model path unavailable in WSL: {model_source}")
        need_server = any(_state(cell, args.output_root) == "pending" for cell in model_cells)
        with ExitStack() as stack:
            server_process = None
            pid_path = None
            if need_server and args.manage_server:
                server_process, pid_path = runtime._start_server(
                    repository=repository,
                    distribution=args.distribution,
                    model_key=model_key,
                    served_model_name=served_model_name,
                    model_snapshot=model_source,
                    port=args.port,
                    context_tokens=args.context_tokens,
                    stack=stack,
                    server_root=repository / "artifacts" / "full_study_servers",
                    record_token_uncertainty=True,
                    uncertainty_samples=3,
                )
            if need_server:
                runtime._wait_for_model(base_url, served_model_name, server_process)
            try:
                for index, cell in enumerate(model_cells, start=1):
                    state = _state(cell, args.output_root)
                    print(f"[{model_key} {index}/{len(model_cells)}] {cell.run_id}: {state}")
                    if state == "evaluated":
                        continue
                    if state == "pending":
                        code = runtime._run_agent(
                            cell,
                            repository=repository,
                            distribution=args.distribution,
                            agent_python=args.agent_python,
                            base_url=base_url,
                            served_model_name=served_model_name,
                            condition_manifest=args.conditions,
                            output_root=args.output_root,
                            request_log=(
                                repository
                                / "artifacts"
                                / "full_study_servers"
                                / f"{model_key}.requests.jsonl"
                            ),
                            require_uncertainty=True,
                        )
                        runtime._append_event(
                            args.events,
                            {"event": "agent_finished", "run_id": cell.run_id, "return_code": code},
                        )
                        if code != 0:
                            failures.append(cell.run_id)
                    run_dir = args.output_root / cell.run_id
                    record_path = run_dir / "run_record.json"
                    if not record_path.is_file():
                        if cell.run_id not in failures:
                            failures.append(cell.run_id)
                        continue
                    record = _load(record_path)
                    harness_retry = _rerunnable_harness_failure(record, run_dir)
                    if (
                        record.get("status") == "infrastructure_failure_rerunnable"
                        and not harness_retry
                    ):
                        continue
                    if (
                        record.get("status")
                        not in {
                            "completed_valid_success",
                            "completed_valid_agent_failure",
                        }
                        and not harness_retry
                    ):
                        failures.append(cell.run_id)
                        continue
                    attachment = record.get("uncertainty_attachment") or {}
                    if (
                        int(record.get("confidence_probe_count", 0)) != 4
                        or int(attachment.get("missing_response_events", -1)) != 0
                        or not record.get("uncertainty_instrumentation_usage")
                    ):
                        failures.append(cell.run_id)
                        continue
                    if harness_retry:
                        _archive_harness_error_summary(run_dir)
                        _archive_harness_report(repository, served_model_name, cell)
                    (run_dir / "evaluation").mkdir(exist_ok=True)
                    code, report_path = runtime._run_evaluation(
                        cell,
                        repository=repository,
                        distribution=args.distribution,
                        harness_python=args.harness_python,
                        harness_dataset=args.harness_dataset,
                        output_root=args.output_root,
                        model_id=served_model_name,
                        timeout_seconds=args.evaluation_timeout,
                        offline_cache=args.harness_offline_cache,
                        offline_adapter=args.harness_offline_adapter,
                    )
                    if code != 0 or not _is_file(report_path):
                        failure = {
                            "schema_version": 1,
                            "run_id": cell.run_id,
                            "return_code": code,
                            "expected_report": str(report_path),
                            "harness_raw_cache_sha256": harness_cache_sha256,
                            "harness_network_mode": "offline_local_image_git_objects",
                        }
                        _write_json(
                            runtime._harness_failure_marker(run_dir),
                            failure,
                        )
                        failures.append(cell.run_id)
                        continue
                    attach = subprocess.run(
                        [
                            sys.executable,
                            "scripts/record_run_evaluation.py",
                            str(report_path),
                            "--run-dir",
                            str(run_dir),
                            "--harness-cache",
                            str(args.harness_offline_cache),
                        ],
                        check=False,
                    )
                    if attach.returncode != 0:
                        failures.append(cell.run_id)
                    elif (run_dir / "evaluation" / "summary.json").is_file():
                        runtime._archive_harness_failure(run_dir)
            finally:
                if server_process is not None and pid_path is not None:
                    runtime._stop_server(
                        server_process, pid_path, args.distribution, model_key
                    )
        _write_runtime_status(args.status_out, all_cells, args.output_root, failures)

    _write_runtime_status(args.status_out, all_cells, args.output_root, failures)
    if failures:
        raise SystemExit(
            f"Full-study slice finished with {len(set(failures))} preserved failures"
        )


if __name__ == "__main__":
    main()
