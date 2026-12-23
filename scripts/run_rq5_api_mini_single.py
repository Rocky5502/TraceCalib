from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import litellm
import pyarrow.parquet as parquet
import yaml
from minisweagent.agents import get_agent
from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name
from minisweagent.utils.serialize import recursive_merge

from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
from tracecalib.config import load_yaml
from tracecalib.features import CHECKPOINTS
from tracecalib.instrumentation.confidence import confidence_prompt, parse_verbal_confidence
from tracecalib.instrumentation.redaction import redact_text
from tracecalib.instrumentation.schema import RunRecord, RunStatus, Stage, TraceEvent
from tracecalib.instrumentation.store import AppendOnlyJsonlStore
from tracecalib.pilot.conditions import CONDITIONS, apply_condition, load_condition_manifest
from tracecalib.pilot.patches import canonicalize_patch

LEDGER_FIELDS = [
    "run_id",
    "protocol_id",
    "phase",
    "task_id",
    "condition",
    "call_index",
    "provider",
    "requested_model",
    "returned_model",
    "started_at_utc",
    "completed_at_utc",
    "request_messages_sha256",
    "system_prompt_sha256",
    "user_prompt_sha256",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "latency_seconds",
    "attempt_count",
    "http_status",
    "finish_reason",
    "status",
    "provider_error",
    "request_id",
    "system_fingerprint",
    "estimated_charge_cny",
    "actual_charge_cny",
    "response_sha256",
    "response_contract_match",
]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_hash(value: Any) -> str:
    return _sha256_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _load_secret(path: Path) -> str:
    values = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    values = [value for value in values if value and not value.startswith("#")]
    if len(values) != 1 or "=" in values[0]:
        raise ValueError("Gateway key file must contain one unlabeled value")
    return values[0]


def _load_instance(dataset: Path, instance_id: str) -> dict[str, Any]:
    rows = [
        row for row in parquet.read_table(dataset).to_pylist() if row["instance_id"] == instance_id
    ]
    if len(rows) != 1:
        raise SystemExit(f"Expected one frozen row for {instance_id}; found {len(rows)}")
    return rows[0]


def _estimate_cny(
    model: str, input_tokens: int, output_tokens: int, pricing: dict[str, Any]
) -> float:
    spec = pricing["models"][model]
    native = (
        input_tokens * float(spec["input_per_million"])
        + output_tokens * float(spec["output_per_million"])
    ) / 1_000_000
    native *= float(spec.get("billing_multiplier", 1.0))
    if spec["currency"] == "USD":
        native *= float(pricing["usd_to_cny_budget_rate"])
    return round(native, 6)


class ApiLedger:
    def __init__(
        self,
        *,
        path: Path,
        run_id: str,
        protocol_id: str,
        family: str,
        model: str,
        task_id: str,
        condition: str,
        pricing: dict[str, Any],
        global_ceiling_cny: float,
        smoke_ceiling_cny: float,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.protocol_id = protocol_id
        self.family = family
        self.model = model
        self.task_id = task_id
        self.condition = condition
        self.pricing = pricing
        self.global_ceiling_cny = global_ceiling_cny
        self.smoke_ceiling_cny = smoke_ceiling_cny
        self.rows = self._read()
        self.call_index = 1 + max(
            (int(row.get("call_index") or 0) for row in self.rows if row.get("run_id") == run_id),
            default=0,
        )

    def _read(self) -> list[dict[str, str]]:
        if not self.path.is_file():
            return []
        with self.path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)
        temporary.replace(self.path)

    def total_spend(self) -> float:
        return sum(float(row.get("estimated_charge_cny") or 0) for row in self.rows)

    def smoke_spend(self) -> float:
        return sum(
            float(row.get("estimated_charge_cny") or 0)
            for row in self.rows
            if str(row.get("phase", "")).startswith("agent_smoke")
        )

    def guard(self, messages: list[dict[str, Any]], max_tokens: int) -> None:
        approximate_input = max(1, len(json.dumps(messages, ensure_ascii=False)) // 3)
        next_upper = _estimate_cny(self.model, approximate_input, max_tokens, self.pricing)
        if self.total_spend() + next_upper > self.global_ceiling_cny:
            raise RuntimeError("RQ5_API_GLOBAL_BUDGET_GUARD")
        if self.smoke_spend() + next_upper > self.smoke_ceiling_cny:
            raise RuntimeError("RQ5_API_AGENT_SMOKE_BUDGET_GUARD")

    def append(
        self,
        *,
        phase: str,
        messages: list[dict[str, Any]],
        started: datetime,
        completed: datetime,
        attempt: int,
        status: str,
        provider_error: str,
        returned_model: str = "NOT_EXPOSED",
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        http_status: str | int = "",
        finish_reason: str = "NOT_EXPOSED",
        request_id: str = "NOT_EXPOSED",
        system_fingerprint: str = "NOT_EXPOSED",
        content: str = "",
    ) -> None:
        system = "\n".join(
            str(item.get("content", "")) for item in messages if item.get("role") == "system"
        )
        users = "\n".join(
            str(item.get("content", "")) for item in messages if item.get("role") == "user"
        )
        charge = _estimate_cny(self.model, input_tokens, output_tokens, self.pricing)
        self.rows.append(
            {
                "run_id": self.run_id,
                "protocol_id": self.protocol_id,
                "phase": phase,
                "task_id": self.task_id,
                "condition": self.condition,
                "call_index": self.call_index,
                "provider": self.family,
                "requested_model": self.model,
                "returned_model": returned_model,
                "started_at_utc": started.isoformat(),
                "completed_at_utc": completed.isoformat(),
                "request_messages_sha256": _canonical_hash(messages),
                "system_prompt_sha256": _sha256_text(system),
                "user_prompt_sha256": _sha256_text(users),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_tokens": cached_tokens,
                "latency_seconds": round((completed - started).total_seconds(), 3),
                "attempt_count": attempt,
                "http_status": http_status,
                "finish_reason": finish_reason,
                "status": status,
                "provider_error": provider_error,
                "request_id": request_id,
                "system_fingerprint": system_fingerprint,
                "estimated_charge_cny": f"{charge:.6f}",
                "actual_charge_cny": "NOT_EXPOSED",
                "response_sha256": _sha256_text(content),
                "response_contract_match": "N/A",
            }
        )
        self.call_index += 1
        self._write()


class AuditedGatewayModel(LitellmTextbasedModel):
    def __init__(self, *, audit_ledger: ApiLedger, exact_model_id: str, **kwargs: Any):
        self.audit_ledger = audit_ledger
        self.exact_model_id = exact_model_id
        self.physical_attempt = 0
        super().__init__(**kwargs)

    def _query(self, messages: list[dict[str, str]], **kwargs: Any):
        self.physical_attempt += 1
        max_tokens = int(self.config.model_kwargs.get("max_tokens", 1024))
        self.audit_ledger.guard(messages, max_tokens)
        started = datetime.now(UTC)
        try:
            response = litellm.completion(
                model=self.config.model_name,
                messages=messages,
                **(self.config.model_kwargs | kwargs),
            )
        except Exception as exc:
            completed = datetime.now(UTC)
            self.audit_ledger.append(
                phase="agent_smoke_primary",
                messages=messages,
                started=started,
                completed=completed,
                attempt=self.physical_attempt,
                status="INFRASTRUCTURE_FAILURE",
                provider_error=type(exc).__name__,
            )
            raise
        completed = datetime.now(UTC)
        raw = response.model_dump(mode="json")
        usage = raw.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        content = str(raw["choices"][0]["message"].get("content") or "")
        returned_model = str(raw.get("model") or "NOT_EXPOSED")
        exact_match = returned_model == self.exact_model_id
        self.audit_ledger.append(
            phase="agent_smoke_primary",
            messages=messages,
            started=started,
            completed=completed,
            attempt=self.physical_attempt,
            status="VALID" if exact_match else "INFRASTRUCTURE_FAILURE",
            provider_error="" if exact_match else "MODEL_ID_MISMATCH",
            returned_model=returned_model,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(details.get("cached_tokens") or 0),
            http_status=200,
            finish_reason=str(raw["choices"][0].get("finish_reason") or "NOT_EXPOSED"),
            request_id=str(raw.get("id") or "NOT_EXPOSED"),
            system_fingerprint=str(raw.get("system_fingerprint") or "NOT_EXPOSED"),
            content=content,
        )
        if not exact_match:
            raise RuntimeError("Gateway returned a different model ID")
        return response


def _run_probe(
    *,
    base_url: str,
    key: str,
    model: str,
    messages: list[dict[str, str]],
    ledger: ApiLedger,
    private_path: Path,
    max_tokens: int = 1024,
    phase: str = "agent_smoke_probe",
) -> tuple[float, int, int, str]:
    ledger.guard(messages, max_tokens)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    last_error = ""
    for attempt in range(1, 4):
        started = datetime.now(UTC)
        response: httpx.Response | None = None
        try:
            with httpx.Client(timeout=180.0) as client:
                response = client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=payload,
                )
            data = response.json()
            retryable = response.status_code == 429 or response.status_code >= 500
            if retryable:
                last_error = f"HTTP_{response.status_code}"
                ledger.append(
                    phase=phase,
                    messages=messages,
                    started=started,
                    completed=datetime.now(UTC),
                    attempt=attempt,
                    status="INFRASTRUCTURE_FAILURE",
                    provider_error=last_error,
                    http_status=response.status_code,
                )
                if attempt < 3:
                    time.sleep(2 ** (attempt - 1))
                    continue
                raise RuntimeError(last_error)
            response.raise_for_status()
            content = str(data["choices"][0]["message"].get("content") or "")
            returned = str(data.get("model") or "NOT_EXPOSED")
            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            value = parse_verbal_confidence(content)
            if returned != model:
                raise RuntimeError("MODEL_ID_MISMATCH")
            completed = datetime.now(UTC)
            ledger.append(
                phase=phase,
                messages=messages,
                started=started,
                completed=completed,
                attempt=attempt,
                status="VALID",
                provider_error="",
                returned_model=returned,
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                cached_tokens=int(details.get("cached_tokens") or 0),
                http_status=response.status_code,
                finish_reason=str(data["choices"][0].get("finish_reason") or "NOT_EXPOSED"),
                request_id=str(data.get("id") or "NOT_EXPOSED"),
                system_fingerprint=str(data.get("system_fingerprint") or "NOT_EXPOSED"),
                content=content,
            )
            private_path.parent.mkdir(parents=True, exist_ok=True)
            private_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            return (
                value,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                _sha256_text(content),
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = type(exc).__name__
            ledger.append(
                phase=phase,
                messages=messages,
                started=started,
                completed=datetime.now(UTC),
                attempt=attempt,
                status="INFRASTRUCTURE_FAILURE",
                provider_error=last_error,
            )
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
                continue
            raise
        except Exception as exc:
            if response is not None and response.is_success:
                data = response.json()
                usage = data.get("usage") or {}
                content = str(
                    (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                )
                ledger.append(
                    phase=phase,
                    messages=messages,
                    started=started,
                    completed=datetime.now(UTC),
                    attempt=attempt,
                    status="INFRASTRUCTURE_FAILURE",
                    provider_error=type(exc).__name__,
                    returned_model=str(data.get("model") or "NOT_EXPOSED"),
                    input_tokens=int(usage.get("prompt_tokens") or 0),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    http_status=response.status_code,
                    content=content,
                )
            elif response is not None:
                ledger.append(
                    phase=phase,
                    messages=messages,
                    started=started,
                    completed=datetime.now(UTC),
                    attempt=attempt,
                    status="INFRASTRUCTURE_FAILURE",
                    provider_error=f"HTTP_{response.status_code}",
                    http_status=response.status_code,
                )
            raise
    raise RuntimeError(last_error or "PROBE_FAILED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one frozen RQ5 API mini-SWE-agent smoke")
    parser.add_argument("instance_id")
    parser.add_argument("family", choices=["openai", "anthropic", "deepseek", "google"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="clean")
    parser.add_argument(
        "--freeze", type=Path, default=Path("artifacts/frozen/rq5_api_execution_protocol.json")
    )
    parser.add_argument("--pricing", type=Path, default=Path("configs/api_pricing_snapshot.yaml"))
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--condition-manifest",
        type=Path,
        default=Path("artifacts/study_condition_manifest.amendment02.json"),
    )
    parser.add_argument(
        "--ledger", type=Path, default=Path("artifacts/analysis/rq5_api/api_cost_ledger.csv")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("artifacts/private/rq5_api/agent_smoke")
    )
    args = parser.parse_args()

    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    if frozen.get("status") != "FROZEN":
        raise SystemExit("RQ5 API protocol is not frozen")
    smoke_scope = frozen.get("agent_smoke", {})
    if args.instance_id != smoke_scope.get("instance_id") or args.condition != "clean":
        raise SystemExit("Requested cell is outside the frozen agent-smoke scope")
    exact_model = str(frozen["models"][args.family])
    pricing = yaml.safe_load(args.pricing.read_text(encoding="utf-8"))
    key = _load_secret(args.key_file)
    instance = _load_instance(args.dataset, args.instance_id)
    condition_manifest = (
        load_condition_manifest(args.condition_manifest) if args.condition != "clean" else None
    )
    instance, condition_metadata = apply_condition(instance, args.condition, condition_manifest)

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
    operational_constraints = str(frozen["main_scope"]["operational_constraints"])
    override = {
        "agent": {
            "system_template": base_config["agent"]["system_template"]
            + "\n"
            + operational_constraints,
            "step_limit": int(frozen["main_scope"]["step_limit"]),
            "wall_time_limit_seconds": int(frozen["main_scope"]["wall_time_limit_seconds"]),
            "cost_limit": 0,
            "output_path": trajectory_path,
        },
        "environment": {
            "environment_class": "docker",
            "image": get_swebench_docker_image_name(instance),
            "run_args": ["--rm", "--network", "none"],
        },
        "model": {
            "model_name": f"openai/{exact_model}",
            "model_class": "litellm_textbased",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                "custom_llm_provider": "openai",
                "api_base": frozen["gateway"]["base_url"],
                "temperature": 0.0,
                "max_tokens": int(frozen["request_contract"]["max_tokens"]),
                "stream": False,
                "drop_params": True,
                "num_retries": 0,
            },
        },
    }
    config = recursive_merge(base_config, override)
    ledger = ApiLedger(
        path=args.ledger,
        run_id=args.run_id,
        protocol_id=frozen["protocol_id"],
        family=args.family,
        model=exact_model,
        task_id=args.instance_id,
        condition=args.condition,
        pricing=pricing,
        global_ceiling_cny=float(frozen["budget"]["hard_ceiling_cny"]),
        smoke_ceiling_cny=float(smoke_scope["hard_ceiling_cny"]),
    )
    requested_at = datetime.now(UTC)
    started = time.perf_counter()
    env = None
    agent = None
    submission = ""
    exit_status = "not_started"
    infrastructure_reason = None
    status = RunStatus.COMPLETED_VALID_AGENT_FAILURE
    baseline_dirty_files: list[str] = []
    previous_key = os.environ.get("OPENAI_API_KEY")
    previous_retries = os.environ.get("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT")
    os.environ["OPENAI_API_KEY"] = key
    os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "3"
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
        model = AuditedGatewayModel(
            audit_ledger=ledger,
            exact_model_id=exact_model,
            **config["model"],
        )
        agent = get_agent(model, env, config["agent"], default_type="default")
        info = agent.run(str(instance["problem_statement"]))
        exit_status = str(info.get("exit_status", ""))
        submission = str(info.get("submission", ""))
        if not submission.strip():
            exclusions = " ".join(shlex.quote(f":(exclude){path}") for path in baseline_dirty_files)
            command = "git -c core.fileMode=false diff --binary -- . ':(exclude)patch.txt'"
            if exclusions:
                command += f" {exclusions}"
            diff_output = env.execute({"command": command}, timeout=120)
            if diff_output.get("returncode") == 0:
                submission = str(diff_output.get("output", ""))
    except Exception as exc:
        status = RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE
        exit_status = type(exc).__name__
        infrastructure_reason = redact_text(str(exc), (key,))[:2000]
        if agent is not None:
            agent.save(trajectory_path, {"info": {"wrapper_exception_type": type(exc).__name__}})
    finally:
        if env is not None:
            env.cleanup()
        if previous_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = previous_key
        if previous_retries is None:
            os.environ.pop("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", None)
        else:
            os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = previous_retries

    messages = agent.messages if agent is not None else []
    if agent is not None and not trajectory_path.exists():
        agent.save(trajectory_path)
    submission = canonicalize_patch(submission)
    prediction_path.write_text(
        json.dumps(
            [
                {
                    "model_name_or_path": exact_model,
                    "instance_id": args.instance_id,
                    "model_patch": submission,
                }
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    context = AdapterContext(
        run_id=args.run_id,
        task_id=args.instance_id,
        repository=str(instance["repo"]),
        agent_id="mini_swe_agent",
        model_id=exact_model,
        provider=f"zhizengzeng_gateway/{args.family}",
        seed=20260825,
    )
    normalized = MiniSweAgentAdapter(context).normalize_messages(messages)
    normalized = [
        event.model_copy(update={"metadata": event.metadata | {"logprobs": "LOGPROBS_UNAVAILABLE"}})
        for event in normalized
    ]
    probes: list[dict[str, Any]] = []
    if status != RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE and normalized:
        for index, checkpoint in enumerate(CHECKPOINTS):
            try:
                prompt = confidence_prompt(
                    str(instance["problem_statement"]), normalized, checkpoint
                )
                value, probe_in, probe_out, response_hash = _run_probe(
                    base_url=frozen["gateway"]["base_url"],
                    key=key,
                    model=exact_model,
                    messages=prompt,
                    ledger=ledger,
                    private_path=run_dir / f"probe_{index + 1}.json",
                )
                probes.append(
                    {
                        "checkpoint": checkpoint,
                        "verbal_confidence": value,
                        "input_tokens": probe_in,
                        "output_tokens": probe_out,
                        "response_sha256": response_hash,
                    }
                )
                normalized.append(
                    TraceEvent(
                        run_id=args.run_id,
                        step_id=max(event.step_id for event in normalized) + 1,
                        progress=checkpoint,
                        stage=Stage.OTHER,
                        event_type="uncertainty_probe",
                        agent_id="mini_swe_agent",
                        model_id=exact_model,
                        provider=f"zhizengzeng_gateway/{args.family}",
                        task_id=args.instance_id,
                        repository=str(instance["repo"]),
                        seed=20260825,
                        model_response_ref=f"sha256:{response_hash}",
                        input_tokens=probe_in,
                        output_tokens=probe_out,
                        uncertainty={"verbal_confidence": value},
                        metadata={
                            "measurement_only": True,
                            "probe_contract": "standardized_prefix_confidence_v1",
                            "logprobs": "LOGPROBS_UNAVAILABLE",
                        },
                    )
                )
            except Exception as exc:
                status = RunStatus.INVALID_TRACE
                infrastructure_reason = redact_text(
                    f"confidence probe failed: {type(exc).__name__}: {exc}", (key,)
                )[:2000]
                break
    if not normalized:
        status = RunStatus.INVALID_TRACE
        infrastructure_reason = infrastructure_reason or "No reconstructable native messages"

    store = AppendOnlyJsonlStore(normalized_path)
    for event in normalized:
        store.append_event(event)
    run_rows = [row for row in ledger.rows if row.get("run_id") == args.run_id]
    input_tokens = sum(int(row.get("input_tokens") or 0) for row in run_rows)
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in run_rows)
    spend_cny = sum(float(row.get("estimated_charge_cny") or 0) for row in run_rows)
    primary_responses = sum(
        row.get("phase") == "agent_smoke_primary" and row.get("status") == "VALID"
        for row in run_rows
    )
    coverage = {
        "genuine_response_events": primary_responses,
        "checkpoint_probe_events": len(probes),
        "required_checkpoint_probe_events": len(CHECKPOINTS),
        "verbal_confidence_complete": len(probes) == len(CHECKPOINTS),
        "token_logprobs": "LOGPROBS_UNAVAILABLE",
        "common_black_box_contract_complete": bool(normalized) and len(probes) == len(CHECKPOINTS),
    }
    if not coverage["common_black_box_contract_complete"]:
        status = RunStatus.INVALID_TRACE
    agents = load_yaml("configs/agents.yaml")["agents"]
    record = RunRecord(
        run_id=args.run_id,
        task_id=args.instance_id,
        repository=str(instance["repo"]),
        repository_commit=str(instance["base_commit"]),
        benchmark_version="SWE-bench_Verified@c104f84",
        dataset_revision="c104f84",
        agent_id="mini_swe_agent",
        agent_revision=agents["mini_swe_agent"]["revision"],
        model_id=exact_model,
        model_revision=f"gateway-id@{frozen['provider_accessed_at_utc']}",
        provider=f"zhizengzeng_gateway/{args.family}",
        deployment="remote_black_box_api",
        quantization=None,
        condition=args.condition,
        seed=20260825,
        requested_at_utc=requested_at,
        completed_at_utc=datetime.now(UTC),
        status=status,
        resolved=None,
        infrastructure_reason=infrastructure_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tool_calls=sum(1 for event in normalized if event.action),
        tests_run=sum(1 for event in normalized if event.action and "test" in event.action.lower()),
        wall_seconds=time.perf_counter() - started,
        estimated_cost_usd=spend_cny / float(pricing["usd_to_cny_budget_rate"]),
        trace_path=str(normalized_path),
        prediction_path=str(prediction_path),
    )
    record_payload = record.model_dump(mode="json") | {
        "protocol_id": frozen["protocol_id"],
        "native_trajectory_path": str(trajectory_path),
        "native_exit_status": exit_status,
        "submission_sha256": _sha256_text(submission),
        "base_agent_config_sha256": hashlib.sha256(base_config_path.read_bytes()).hexdigest(),
        "operational_constraints_sha256": _sha256_text(operational_constraints),
        "condition_metadata": condition_metadata,
        "uncertainty_coverage": coverage,
        "api_call_count": len(run_rows),
        "estimated_cost_cny": round(spend_cny, 6),
        "private_secret_scan_pass": all(
            key not in path.read_text(encoding="utf-8", errors="ignore")
            for path in run_dir.rglob("*")
            if path.is_file()
        ),
    }
    run_record_path.write_text(json.dumps(record_payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "status": status,
                "calls": len(run_rows),
                "probe_count": len(probes),
                "estimated_cost_cny": round(spend_cny, 6),
            },
            indent=2,
        )
    )
    if status in {RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE, RunStatus.INVALID_TRACE}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
