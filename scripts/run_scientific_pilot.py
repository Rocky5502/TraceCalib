from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from tracecalib.config import load_yaml
from tracecalib.pilot.matrix import AGENTS, LOCAL_MODELS, PilotCell, build_matrix, cell_state


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wsl_path(path: Path) -> str:
    # Do not dereference Linux symlinks through Windows. WSL virtualenv executables are
    # valid inside the distribution but can raise WinError 1920 when Path.resolve/stat
    # attempts to inspect them from Windows.
    resolved = path.absolute()
    drive = resolved.drive.rstrip(":").lower()
    if len(drive) != 1:
        raise ValueError(f"Unsupported Windows path for WSL: {resolved}")
    tail = resolved.as_posix().split(":", maxsplit=1)[1].lstrip("/")
    return f"/mnt/{drive}/{tail}"


def _wsl_executable_exists(path: Path, distribution: str) -> bool:
    completed = subprocess.run(
        ["wsl.exe", "-d", distribution, "--", "test", "-x", _wsl_path(path)],
        check=False,
    )
    return completed.returncode == 0


def _resolve_snapshot(cache_manifest: dict[str, Any], model_id: str, revision: str) -> str:
    entry = cache_manifest.get(model_id)
    if not isinstance(entry, dict) or revision not in entry.get("revisions", []):
        raise ValueError(f"Exact cached revision is not recorded for {model_id}@{revision}")
    suffix = f"/snapshots/{revision}"
    matches = [
        str(path)
        for path in entry.get("snapshot_paths", [])
        if str(path).replace("\\", "/").endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one exact snapshot path for {model_id}@{revision}")
    return matches[0]


def _wsl_directory_exists(path: str, distribution: str) -> bool:
    completed = subprocess.run(
        ["wsl.exe", "-d", distribution, "--", "test", "-d", path],
        check=False,
    )
    return completed.returncode == 0


def _agent_runtime_ready(repository: Path, agent_python: Path, distribution: str) -> bool:
    import_smoke = (
        "import sys; from minisweagent.agents import get_agent; "
        "sys.path.insert(0, 'external/Agentless'); "
        "from agentless.fl.localize import localize_instance; "
        "from agentless.repair.repair import process_loc; "
        "assert get_agent and localize_instance and process_loc"
    )
    command = f"cd {shlex.quote(_wsl_path(repository))} && env PYTHONPATH=src " + shlex.join(
        [_wsl_path(agent_python), "-c", import_smoke]
    )
    completed = subprocess.run(
        ["wsl.exe", "-d", distribution, "--", "bash", "-lc", command],
        check=False,
    )
    return completed.returncode == 0


def _append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"captured_at_utc": datetime.now(UTC).isoformat()} | event
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _health(base_url: str) -> dict[str, Any] | None:
    url = base_url.removesuffix("/v1").rstrip("/") + "/healthz"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
            value = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _wait_for_model(
    base_url: str,
    served_model_name: str,
    process: subprocess.Popen[str] | None,
    timeout_seconds: int = 900,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Local model server exited with code {process.returncode}")
        health = _health(base_url)
        if health and health.get("status") == "ok":
            if health.get("model") != served_model_name:
                raise RuntimeError(
                    f"Local endpoint serves {health.get('model')!r}, expected {served_model_name!r}"
                )
            return
        time.sleep(5)
    raise TimeoutError(f"Local model server did not become ready within {timeout_seconds}s")


def _start_server(
    *,
    repository: Path,
    distribution: str,
    model_key: str,
    served_model_name: str,
    model_snapshot: str,
    port: int,
    context_tokens: int,
    stack: ExitStack,
    server_root: Path | None = None,
    record_token_uncertainty: bool = False,
    uncertainty_samples: int = 1,
) -> tuple[subprocess.Popen[str], Path]:
    server_root = server_root or repository / "artifacts" / "pilot_servers"
    server_root.mkdir(parents=True, exist_ok=True)
    log_path = server_root / f"{model_key}.log"
    pid_path = server_root / f"{model_key}.pid"
    provenance_path = server_root / f"{model_key}.provenance.json"
    request_log = server_root / f"{model_key}.requests.jsonl"
    log_handle = stack.enter_context(log_path.open("a", encoding="utf-8", newline="\n"))
    wsl_repository = _wsl_path(repository)
    wsl_pid = _wsl_path(pid_path)
    server_args = [
        ".venv-wsl/bin/python",
        "scripts/serve_local_openai.py",
        model_key,
        "--port",
        str(port),
        "--served-model-name",
        served_model_name,
        "--model-path",
        model_snapshot,
        "--context-tokens",
        str(context_tokens),
        "--request-log",
        _wsl_path(request_log),
        "--provenance-out",
        _wsl_path(provenance_path),
    ]
    if record_token_uncertainty:
        server_args.append("--record-token-uncertainty")
    server_args.extend(["--uncertainty-samples", str(uncertainty_samples)])
    command = (
        f"cd {shlex.quote(wsl_repository)} && "
        f"printf '%s' \"$$\" > {shlex.quote(wsl_pid)} && "
        "exec env PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 " + shlex.join(server_args)
    )
    process = subprocess.Popen(
        ["wsl.exe", "-d", distribution, "--", "bash", "-lc", command],
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return process, pid_path


def _stop_server(
    process: subprocess.Popen[str],
    pid_path: Path,
    distribution: str,
    model_key: str,
) -> None:
    wsl_pid = _wsl_path(pid_path)
    expected = shlex.quote(model_key)
    command = (
        f"pid=$(cat {shlex.quote(wsl_pid)} 2>/dev/null) || exit 0; "
        "case \"$pid\" in (*[!0-9]*|'') exit 3;; esac; "
        "cmd=$(tr '\\0' ' ' < \"/proc/$pid/cmdline\" 2>/dev/null) || exit 0; "
        f'case "$cmd" in (*serve_local_openai.py*{expected}*) kill -TERM "$pid";; '
        "(*) exit 4;; esac"
    )
    subprocess.run(
        ["wsl.exe", "-d", distribution, "--", "bash", "-lc", command],
        check=False,
        timeout=30,
    )
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=15)


def _export_harness_dataset(parquet_path: Path, task_ids: set[str], output: Path) -> None:
    rows = [
        row
        for row in parquet.read_table(parquet_path).to_pylist()
        if row["instance_id"] in task_ids
    ]
    if {row["instance_id"] for row in rows} != task_ids or len(rows) != len(task_ids):
        raise ValueError("Frozen parquet does not contain each selected pilot task exactly once")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows) + "\n", encoding="utf-8")


def _build_offline_harness_cache(
    *,
    repository: Path,
    distribution: str,
    harness_python: Path,
    dataset: Path,
    tasks: Path,
    output: Path,
) -> str:
    command = (
        f"cd {shlex.quote(_wsl_path(repository))} && "
        + shlex.join(
            [
                _wsl_path(harness_python),
                "scripts/build_swebench_offline_cache.py",
                "--dataset",
                _wsl_path(dataset),
                "--tasks",
                _wsl_path(tasks),
                "--output",
                _wsl_path(output),
            ]
        )
    )
    completed = subprocess.run(
        ["wsl.exe", "-d", distribution, "--", "bash", "-lc", command],
        check=False,
    )
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError("Failed to build the verified offline SWE-bench raw-file cache")
    return _sha256(output)


def _harness_failure_marker(run_dir: Path) -> Path:
    canonical = run_dir / "evaluation" / "infrastructure_failure.json"
    if sys.platform == "win32" and len(str(canonical.resolve())) >= 260:
        return run_dir / "evaluation" / "infra_failure.json"
    return canonical


def _archive_harness_failure(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "evaluation" / "infrastructure_failure.json",
        run_dir / "evaluation" / "infra_failure.json",
    ]
    marker = next((candidate for candidate in candidates if candidate.is_file()), None)
    if marker is None:
        return None
    attempts = run_dir / "evaluation" / "attempts"
    attempts.mkdir(exist_ok=True)
    digest = _sha256(marker)[:16]
    destination = attempts / f"infrastructure_failure.{digest}.json"
    if destination.exists():
        destination = attempts / (
            "infrastructure_failure."
            + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            + ".json"
        )
    marker.rename(destination)
    return destination


def _run_agent(
    cell: PilotCell,
    *,
    repository: Path,
    distribution: str,
    agent_python: Path,
    base_url: str,
    served_model_name: str,
    condition_manifest: Path,
    output_root: Path,
    request_log: Path | None = None,
    require_uncertainty: bool = False,
) -> int:
    runner = (
        "scripts/run_mini_single.py"
        if cell.agent_id == "mini_swe_agent"
        else "scripts/run_agentless_single.py"
    )
    run_dir = output_root / cell.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        _wsl_path(agent_python),
        runner,
        cell.instance_id,
        cell.model_key,
        "--run-id",
        cell.run_id,
        "--base-url",
        base_url,
        "--served-model-name",
        served_model_name,
        "--seed",
        str(cell.seed),
        "--condition",
        cell.condition,
        "--condition-manifest",
        _wsl_path(condition_manifest),
        "--output-root",
        _wsl_path(output_root),
    ]
    if request_log is not None:
        command.extend(["--request-log", _wsl_path(request_log)])
    if require_uncertainty:
        command.append("--require-uncertainty")
    wsl_command = f"cd {shlex.quote(_wsl_path(repository))} && env PYTHONPATH=src " + shlex.join(
        command
    )
    with (run_dir / "orchestration.log").open("a", encoding="utf-8", newline="\n") as log:
        completed = subprocess.run(
            ["wsl.exe", "-d", distribution, "--", "bash", "-lc", wsl_command],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return completed.returncode


def _run_evaluation(
    cell: PilotCell,
    *,
    repository: Path,
    distribution: str,
    harness_python: Path,
    harness_dataset: Path,
    output_root: Path,
    model_id: str,
    timeout_seconds: int,
    offline_cache: Path,
    offline_adapter: Path,
) -> tuple[int, Path]:
    run_dir = output_root / cell.run_id
    prediction = run_dir / "prediction.json"
    # The harness repeats run_id in its report filename. A run_id subdirectory makes
    # scikit-learn condition paths hit the Windows MAX_PATH boundary, so keep reports
    # in the common root; the model/run filename is already unique.
    report_root = repository / "artifacts" / "harness_reports"
    report_root.mkdir(parents=True, exist_ok=True)
    report_name = f"{model_id.replace('/', '__')}.{cell.run_id}.json"
    report_path = report_root / report_name
    args = [
        _wsl_path(harness_python),
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        _wsl_path(harness_dataset),
        "--predictions_path",
        _wsl_path(prediction),
        "--instance_ids",
        cell.instance_id,
        "--max_workers",
        "1",
        "--timeout",
        str(timeout_seconds),
        "--cache_level",
        "instance",
        "--namespace",
        "swebench",
        "--run_id",
        cell.run_id,
    ]
    command = (
        f"cd {shlex.quote(_wsl_path(report_root))} && "
        f"env PYTHONPATH={shlex.quote(_wsl_path(offline_adapter))} "
        f"TRACECALIB_SWEBENCH_RAW_CACHE={shlex.quote(_wsl_path(offline_cache))} "
        + shlex.join(args)
    )
    with (run_dir / "evaluation" / "harness.log").open("a", encoding="utf-8", newline="\n") as log:
        completed = subprocess.run(
            ["wsl.exe", "-d", distribution, "--", "bash", "-lc", command],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode == 0:
        deadline = time.monotonic() + 10
        while not report_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.25)
    return completed.returncode, report_path


def _selected_cells(all_cells: Iterable[PilotCell], model_keys: set[str]) -> list[PilotCell]:
    return [cell for cell in all_cells if cell.model_key in model_keys]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan or resume the real local scientific pilot")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--manage-server", action="store_true")
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--model-key", action="append", choices=LOCAL_MODELS)
    parser.add_argument("--agent", action="append", choices=AGENTS)
    parser.add_argument(
        "--condition",
        action="append",
        choices=("clean", "ambiguous_specification", "retrieval_degradation"),
    )
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/pilot_task_manifest.json"))
    parser.add_argument(
        "--conditions", type=Path, default=Path("artifacts/condition_manifest.json")
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--harness-dataset",
        type=Path,
        default=Path("data/cache/scientific_pilot_harness_dataset.json"),
    )
    parser.add_argument(
        "--harness-offline-cache",
        type=Path,
        default=Path("data/cache/swebench_raw_file_cache.json"),
    )
    parser.add_argument(
        "--harness-offline-adapter",
        type=Path,
        default=Path("compat/swebench_offline"),
    )
    parser.add_argument("--harness-python", type=Path, default=Path(".venv-harness-wsl/bin/python"))
    parser.add_argument("--agent-python", type=Path, default=Path(".venv-agents-wsl/bin/python"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--plan-out", type=Path, default=Path("artifacts/scientific_pilot_plan.json")
    )
    parser.add_argument(
        "--events", type=Path, default=Path("artifacts/scientific_pilot_events.jsonl")
    )
    parser.add_argument("--evaluation-timeout", type=int, default=1800)
    args = parser.parse_args()

    repository = Path.cwd().resolve()
    tasks_manifest = _load(args.tasks)
    task_ids = [str(row["instance_id"]) for row in tasks_manifest["tasks"]]
    model_keys = args.model_key or list(LOCAL_MODELS)
    agents = args.agent or list(AGENTS)
    conditions = args.condition or [
        "clean",
        "ambiguous_specification",
        "retrieval_degradation",
    ]
    cells = build_matrix(
        task_ids,
        agents=agents,
        model_keys=model_keys,
        conditions=conditions,
        seed=args.seed,
    )
    state_rows = [cell.as_dict() | {"state": cell_state(cell, args.output_root)} for cell in cells]
    state_counts = {
        state: sum(row["state"] == state for row in state_rows)
        for state in ("pending", "partial", "awaiting_evaluation", "evaluated")
    }
    plan = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scientific_pilot": True,
        "requested_cells": len(cells),
        "expected_full_matrix_cells": 144,
        "matrix_is_full": len(cells) == 144,
        "seed": args.seed,
        "execution_configuration": {
            "model_context_tokens": args.context_tokens,
            "harness_network_mode": "offline_local_image_git_objects",
        },
        "states": state_counts,
        "cells": state_rows,
    }
    args.plan_out.parent.mkdir(parents=True, exist_ok=True)
    args.plan_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Plan: {args.plan_out} ({len(cells)} cells; {state_counts})")
    if not args.execute:
        return

    if not args.conditions.is_file():
        raise SystemExit(
            f"Execution refused: frozen condition manifest does not exist: {args.conditions}"
        )
    condition_manifest = _load(args.conditions)
    if condition_manifest.get("status") != "HUMAN_VALIDATED_FROZEN":
        raise SystemExit("Execution refused: condition manifest is not HUMAN_VALIDATED_FROZEN")
    if not _wsl_executable_exists(args.harness_python, args.distribution):
        raise SystemExit(f"Execution refused: missing harness runtime {args.harness_python}")
    if not _wsl_executable_exists(args.agent_python, args.distribution):
        raise SystemExit(f"Execution refused: missing agent runtime {args.agent_python}")
    if not _agent_runtime_ready(repository, args.agent_python, args.distribution):
        raise SystemExit("Execution refused: pinned agent runtime import smoke failed")
    if not (args.harness_offline_adapter / "sitecustomize.py").is_file():
        raise SystemExit("Execution refused: missing offline SWE-bench requests adapter")
    if any(row["state"] == "partial" for row in state_rows):
        raise SystemExit("Execution refused: partial cell directories require preservation review")
    _export_harness_dataset(args.dataset, set(task_ids), args.harness_dataset)
    harness_cache_sha256 = _build_offline_harness_cache(
        repository=repository,
        distribution=args.distribution,
        harness_python=args.harness_python,
        dataset=args.dataset,
        tasks=args.tasks,
        output=args.harness_offline_cache,
    )
    _append_event(
        args.events,
        {
            "event": "harness_offline_cache_ready",
            "cache_sha256": harness_cache_sha256,
            "network_mode": "offline_local_image_git_objects",
        },
    )

    models = load_yaml("configs/models.yaml")["local_models"]
    cache_manifest = _load(Path("artifacts/local_models.json"))
    base_url = f"http://127.0.0.1:{args.port}/v1"
    orchestration_failures: list[str] = []
    for model_key in model_keys:
        served_model_name = str(models[model_key]["model_id"])
        model_snapshot = _resolve_snapshot(
            cache_manifest,
            served_model_name,
            str(models[model_key]["revision"]),
        )
        if not _wsl_directory_exists(model_snapshot, args.distribution):
            raise RuntimeError(f"Recorded model snapshot is unavailable in WSL: {model_snapshot}")
        model_cells = [cell for cell in cells if cell.model_key == model_key]
        need_server = any(cell_state(cell, args.output_root) == "pending" for cell in model_cells)
        with ExitStack() as stack:
            server_process: subprocess.Popen[str] | None = None
            pid_path: Path | None = None
            if need_server and args.manage_server:
                server_process, pid_path = _start_server(
                    repository=repository,
                    distribution=args.distribution,
                    model_key=model_key,
                    served_model_name=served_model_name,
                    model_snapshot=model_snapshot,
                    port=args.port,
                    context_tokens=args.context_tokens,
                    stack=stack,
                )
            if need_server:
                _wait_for_model(base_url, served_model_name, server_process)
            try:
                for index, cell in enumerate(model_cells, start=1):
                    state = cell_state(cell, args.output_root)
                    print(f"[{model_key} {index}/{len(model_cells)}] {cell.run_id}: {state}")
                    if state == "evaluated":
                        continue
                    if state == "pending":
                        code = _run_agent(
                            cell,
                            repository=repository,
                            distribution=args.distribution,
                            agent_python=args.agent_python,
                            base_url=base_url,
                            served_model_name=served_model_name,
                            condition_manifest=args.conditions,
                            output_root=args.output_root,
                        )
                        _append_event(
                            args.events,
                            {
                                "event": "agent_finished",
                                "run_id": cell.run_id,
                                "return_code": code,
                            },
                        )
                        if code != 0:
                            orchestration_failures.append(cell.run_id)
                    run_dir = args.output_root / cell.run_id
                    record_path = run_dir / "run_record.json"
                    if not record_path.is_file():
                        if cell.run_id not in orchestration_failures:
                            orchestration_failures.append(cell.run_id)
                        _append_event(
                            args.events,
                            {"event": "missing_run_record", "run_id": cell.run_id},
                        )
                        continue
                    record = _load(record_path)
                    if record.get("status") == "infrastructure_failure_rerunnable":
                        _append_event(
                            args.events,
                            {"event": "agent_infrastructure_failure", "run_id": cell.run_id},
                        )
                        continue
                    (run_dir / "evaluation").mkdir(exist_ok=True)
                    code, report_path = _run_evaluation(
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
                    if code != 0 or not report_path.is_file():
                        failure = {
                            "schema_version": 1,
                            "run_id": cell.run_id,
                            "return_code": code,
                            "expected_report": str(report_path),
                            "harness_raw_cache_sha256": harness_cache_sha256,
                            "harness_network_mode": "offline_local_image_git_objects",
                        }
                        _harness_failure_marker(run_dir).write_text(
                            json.dumps(failure, indent=2) + "\n", encoding="utf-8"
                        )
                        _append_event(
                            args.events,
                            {"event": "harness_infrastructure_failure"} | failure,
                        )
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
                    _append_event(
                        args.events,
                        {
                            "event": "evaluation_attached",
                            "run_id": cell.run_id,
                            "return_code": attach.returncode,
                            "harness_raw_cache_sha256": harness_cache_sha256,
                        },
                    )
                    attached_summary = run_dir / "evaluation" / "summary.json"
                    if attach.returncode == 0 and attached_summary.is_file():
                        archived = _archive_harness_failure(run_dir)
                        if archived is not None:
                            _append_event(
                                args.events,
                                {
                                    "event": "prior_harness_failure_archived",
                                    "run_id": cell.run_id,
                                    "path": str(archived),
                                },
                            )
            finally:
                if server_process is not None and pid_path is not None:
                    _stop_server(server_process, pid_path, args.distribution, model_key)
    if orchestration_failures:
        raise SystemExit(
            f"Scientific pilot incomplete: {len(orchestration_failures)} runner failures; "
            "inspect preserved orchestration logs"
        )


if __name__ == "__main__":
    main()
