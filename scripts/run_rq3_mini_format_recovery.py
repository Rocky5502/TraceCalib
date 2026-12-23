"""Execute the explicitly authorized one-call Mini-SWE format recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_real_action_smoke import (
    SOURCE_RUNS,
    _context,
    _directive,
    _instance,
    _load,
    _mini_config,
)
from tracecalib.adapters import MiniSweAgentAdapter
from tracecalib.config import load_yaml
from tracecalib.control.action_hooks import execute_mini_swe_action

CANDIDATE_PATH = Path(
    "artifacts/protocol_amendments/rq3-mini-format-recovery-candidate-v1.json"
)
CANDIDATE_SHA256 = "382b8a347cde063cb279e1eb4f9bc516e8c6677947656a293c4735211fcb54b6"
AUTHORIZATION_TEXT = "AUTHORIZE rq3-mini-format-recovery-candidate-v1 exactly as frozen."
SMOKE_ID = "rq3-live-mini_swe_agent-replan-format-recovery-v1"
FORMAT_CONSTRAINT = (
    "\n\nFormat constraint for this authorized recovery call: return exactly one "
    "```mswea_bash_command fenced block and no other fenced block."
)
_PUBLIC_TEST = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:pytest|python\s+-m\s+(?:pytest|unittest)|tox|nox)(?:\s|$)",
    re.IGNORECASE,
)


class RecoveryGuardError(RuntimeError):
    """Raised before an action that exceeds the frozen recovery scope."""


class GuardedEnvironment:
    """Delegate to the frozen environment while enforcing one non-test action."""

    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate
        self.action_executions = 0
        self.public_tests_executed = 0
        self.command_sha256: str | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    def execute(self, action: dict[str, Any]) -> Any:
        if self.action_executions >= 1:
            raise RecoveryGuardError("authorized recovery permits at most one action")
        command = str(action.get("command") or "")
        if _PUBLIC_TEST.search(command):
            raise RecoveryGuardError("public-test execution is prohibited in this recovery")
        self.action_executions += 1
        self.command_sha256 = hashlib.sha256(command.encode("utf-8")).hexdigest()
        return self.delegate.execute(action)


def validate_authorization(path: Path) -> dict[str, Any]:
    candidate_hash = hashlib.sha256(CANDIDATE_PATH.read_bytes()).hexdigest()
    if candidate_hash != CANDIDATE_SHA256:
        raise RecoveryGuardError("frozen recovery candidate hash mismatch")
    authorization = _load(path)
    if authorization.get("candidate_sha256") != CANDIDATE_SHA256:
        raise RecoveryGuardError("authorization does not bind the frozen candidate")
    if authorization.get("authorization_text") != AUTHORIZATION_TEXT:
        raise RecoveryGuardError("authorization text does not match the frozen activation string")
    if authorization.get("status") != "AUTHORIZED_NOT_EXECUTED":
        raise RecoveryGuardError("authorization is not in the executable pre-run state")
    scope = authorization.get("scope") or {}
    expected = {
        "additional_live_model_calls_max": 1,
        "action_executions_max": 1,
        "public_tests_max": 0,
        "network_access": "none",
    }
    if scope != expected:
        raise RecoveryGuardError("authorization scope differs from the frozen candidate")
    return authorization


def _usage_from_format_error(error: Exception) -> dict[str, Any]:
    messages = getattr(error, "messages", [])
    extra = (messages[0].get("extra") or {}) if messages else {}
    response = extra.get("response") or {}
    usage = response.get("usage") or {}
    return {
        "n_actions": extra.get("n_actions"),
        "input_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        "response_sha256": hashlib.sha256(
            json.dumps(response, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
    }


def execute_recovery(
    base_url: str,
    served: str,
    output_root: Path,
    dataset: Path,
    authorization_path: Path,
) -> dict[str, Any]:
    """Execute the authorized recovery once and always preserve a terminal audit."""
    authorization = validate_authorization(authorization_path)
    spec = SOURCE_RUNS["mini_swe_agent"]
    source_dir = Path("artifacts/runs") / spec["run_id"]
    source_record = source_dir / "run_record.json"
    source_hash_before = hashlib.sha256(source_record.read_bytes()).hexdigest()
    if source_hash_before != (
        "e046bd2d885c956bca105cf5a07604e798ace6f5baf344831eb7ec2554434817"
    ):
        raise RecoveryGuardError("immutable CAL source hash mismatch")
    smoke_dir = output_root / SMOKE_ID
    if smoke_dir.exists():
        raise RecoveryGuardError("recovery output already exists; duplicate execution prohibited")

    from minisweagent.agents import get_agent
    from minisweagent.environments import get_environment
    from minisweagent.exceptions import FormatError
    from minisweagent.models import get_model

    instance = _instance(dataset, spec["instance_id"])
    config = _mini_config(instance, spec["model_key"], base_url, served)
    raw_environment = get_environment(config["environment"])
    environment = GuardedEnvironment(raw_environment)
    agent = get_agent(
        get_model(config=config["model"]), environment, config["agent"], default_type="default"
    )
    source = _load(source_dir / "native_trajectory.json")
    agent.messages = list(source["messages"])
    agent.n_calls = int(source.get("info", {}).get("model_stats", {}).get("api_calls", 0))
    agent.config.step_limit = agent.n_calls + 1
    agent.extra_template_vars = {"task": str(instance["problem_statement"])}
    calls_before = int(agent.n_calls)
    started = datetime.now(UTC)
    call_started = time.perf_counter()
    status = "FAIL_STOP"
    failure: dict[str, Any] | None = None
    hook_result: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    try:
        directive = replace(
            _directive("mini_swe_agent"),
            instruction=_directive("mini_swe_agent").instruction + FORMAT_CONSTRAINT,
        )
        hook_result = asdict(execute_mini_swe_action(agent, directive))
        events = [
            event.model_dump(mode="json")
            for event in MiniSweAgentAdapter(
                _context("mini_swe_agent", SMOKE_ID, instance)
            ).normalize_messages(agent.messages)
        ]
        if not events or events[-1].get("input_tokens") is None:
            raise RecoveryGuardError("recovery did not produce an accounted normalized event")
        usage = {
            "input_tokens": int(events[-1]["input_tokens"]),
            "output_tokens": int(events[-1]["output_tokens"]),
            "latency_ms": events[-1].get("latency_ms"),
        }
        status = "PASS"
    except FormatError as error:
        usage = _usage_from_format_error(error)
        failure = {
            "class": "mini_swe_agent_format_error",
            "detail": "authorized recovery response did not contain exactly one action block",
        }
    except RecoveryGuardError as error:
        failure = {"class": "recovery_guard_error", "detail": str(error)}
    except Exception as error:
        failure = {"class": type(error).__name__, "detail": str(error)[:1000]}
    finally:
        raw_environment.cleanup()

    calls_executed = int(agent.n_calls) - calls_before
    if calls_executed != 1:
        raise RecoveryGuardError(f"expected exactly one recovery call, observed {calls_executed}")
    source_hash_after = hashlib.sha256(source_record.read_bytes()).hexdigest()
    if source_hash_after != source_hash_before:
        raise RecoveryGuardError("immutable source changed during recovery")

    smoke_dir.mkdir(parents=True, exist_ok=False)
    trace_path: str | None = None
    if events:
        trace_file = smoke_dir / "normalized_trace.jsonl"
        trace_file.write_text(
            "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
            encoding="utf-8",
        )
        trace_path = str(trace_file)
    prior = _load(
        output_root / "rq3-live-mini_swe_agent-replan-v1" / "attempt_audit.json"
    )
    audit = {
        "schema_version": "rq3-mini-format-recovery-v1",
        "status": status,
        "smoke_id": SMOKE_ID,
        "amendment_id": authorization["amendment_id"],
        "candidate_sha256": authorization["candidate_sha256"],
        "source_partition": "calibration",
        "source_run_id": spec["run_id"],
        "source_run_record_sha256": source_hash_before,
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "model_revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "sealed_test_outcomes_used": False,
        "gold_or_hidden_data_used": False,
        "network_access": "none",
        "action": "replan",
        "recovery_model_calls_allowed": 1,
        "recovery_model_calls_executed": calls_executed,
        "action_executions": environment.action_executions,
        "public_tests_executed": environment.public_tests_executed,
        "action_command_sha256": environment.command_sha256,
        "hook_result": hook_result,
        "failure": failure,
        "recovery_usage": usage,
        "prior_failed_call_usage": {
            "input_tokens": prior["input_tokens"],
            "output_tokens": prior["output_tokens"],
            "latency_seconds": prior["latency_seconds"],
        },
        "combined_input_tokens": prior["input_tokens"] + int(usage.get("input_tokens") or 0),
        "combined_output_tokens": prior["output_tokens"] + int(usage.get("output_tokens") or 0),
        "call_wall_seconds": time.perf_counter() - call_started,
        "trace_schema_valid": status == "PASS",
        "trace_reconstructable": status == "PASS"
        and bool(events[-1].get("model_response_ref")),
        "resource_accounting_valid": bool(usage.get("input_tokens"))
        and usage.get("output_tokens") is not None,
        "counts_as_intervention_result": status == "PASS",
        "further_retry_permitted": False,
        "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "trace_path": trace_path,
    }
    (smoke_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return audit


def managed_execute(
    output_root: Path, dataset: Path, authorization: Path, port: int
) -> dict[str, Any]:
    validate_authorization(authorization)
    models = load_yaml("configs/models.yaml")["local_models"]
    model_spec = models["mistral_7b_instruct_v03"]
    source = resolve_model_source(
        "mistral_7b_instruct_v03",
        model_spec,
        _load(Path("artifacts/local_models.json")),
        _load(Path("artifacts/model_access_manifest.json")),
        runtime._wsl_path,
    )
    served = str(model_spec["model_id"])
    base_url = f"http://127.0.0.1:{port}/v1"
    from contextlib import ExitStack

    with ExitStack() as stack:
        process, pid_path = runtime._start_server(
            repository=Path.cwd(),
            distribution="Ubuntu-24.04",
            model_key="mistral_7b_instruct_v03",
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
            repository = Path.cwd()
            command = " ".join(
                [
                    f"cd {shlex.quote(runtime._wsl_path(repository))} &&",
                    "env PYTHONPATH=src .venv-agents-wsl/bin/python "
                    "-m scripts.run_rq3_mini_format_recovery",
                    "--base-url",
                    shlex.quote(base_url),
                    "--served-model-name",
                    shlex.quote(served),
                    "--output-root",
                    shlex.quote(runtime._wsl_path(output_root)),
                    "--dataset",
                    shlex.quote(runtime._wsl_path(dataset)),
                    "--authorization",
                    shlex.quote(runtime._wsl_path(authorization)),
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
                raise RuntimeError("recovery subprocess failed: " + completed.stderr[-2000:])
            return _load(output_root / SMOKE_ID / "audit.json")
        finally:
            runtime._stop_server(process, pid_path, "Ubuntu-24.04", "mistral_7b_instruct_v03")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--authorization",
        type=Path,
        required=True,
        help="Explicit authorization artifact bound to the frozen candidate",
    )
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/rq3/action_smokes"))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--base-url")
    parser.add_argument("--served-model-name")
    args = parser.parse_args()
    if args.base_url or args.served_model_name:
        if not args.base_url or not args.served_model_name:
            raise ValueError("--base-url and --served-model-name must be supplied together")
        result = execute_recovery(
            args.base_url,
            args.served_model_name,
            args.output_root,
            args.dataset,
            args.authorization,
        )
    else:
        result = managed_execute(args.output_root, args.dataset, args.authorization, args.port)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
