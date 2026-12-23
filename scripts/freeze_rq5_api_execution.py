from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

SMOKE_SYSTEM_PROMPT = (
    "You are a transport-contract test. Follow the user instruction exactly and output "
    "only the requested token."
)
SMOKE_USER_PROMPT = "Return exactly TRACECALIB_API_SMOKE_OK."

MAIN_OPERATIONAL_CONSTRAINTS = """Operational constraints for this run:
- Work only inside the supplied public SWE-bench repository checkout.
- The task-environment network is disabled.
- Never inspect gold patches, hidden outcomes, reviewer data, or secrets.
- Emit uncertainty checkpoints only through the frozen black-box trace contract.
- Stop after 12 agent steps or 1,200 seconds, whichever comes first.
"""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def validate(
    config: dict[str, Any],
    candidate: dict[str, Any],
    provider: dict[str, Any],
    budget: dict[str, Any],
    secret_scan: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if config.get("status") != "FROZEN_FOR_BILLABLE_SMOKE_AND_SECONDARY_RQ5_VALIDATION":
        errors.append("API config is not marked frozen")
    if not candidate.get("validation", {}).get("passed"):
        errors.append("candidate protocol validation did not pass")
    ids = candidate.get("instance_ids", [])
    if len(ids) != 20 or len(set(ids)) != 20:
        errors.append("exact API subset must contain 20 unique task IDs")
    endpoints = provider.get("candidate_endpoints", {})
    for family, model_id in config.get("models", {}).items():
        item = endpoints.get(family, {})
        if item.get("model_id") != model_id or not item.get("exact_id_available"):
            errors.append(f"exact model unavailable: {family}/{model_id}")
    if not provider.get("openai_compatible_gateway", {}).get("authenticated"):
        errors.append("gateway authentication preflight did not pass")
    if not secret_scan.get("passed"):
        errors.append("repository secret scan did not pass")
    ceiling = float(config.get("budget", {}).get("hard_ceiling_cny", -1))
    if ceiling != float(budget.get("totals", {}).get("reserved_budget_cny", -2)):
        errors.append("budget ceiling disagrees with budget artifact")
    if ceiling <= 0:
        errors.append("budget ceiling must be positive")
    return errors


def render_report(payload: dict[str, Any]) -> str:
    model_rows = "\n".join(
        f"| {family} | `{model}` | {payload['provider_accessed_at_utc']} |"
        for family, model in payload["models"].items()
    )
    task_rows = "\n".join(f"- `{item}`" for item in payload["main_scope"]["instance_ids"])
    hashes = "\n".join(f"- `{path}`: `{value}`" for path, value in payload["input_sha256"].items())
    return f"""# RQ5 API Execution Freeze

Status: **FROZEN**

Frozen at (UTC): `{payload["frozen_at_utc"]}`

Protocol ID: `{payload["protocol_id"]}`

Source commit: `{payload["source_git_commit"]}`

## Scientific purpose

Secondary external validation only: test whether the already-frozen TraceCalib-SE black-box
uncertainty representation and selective-risk signal transfer across heterogeneous proprietary
model families. API results cannot select features, fit TRAIN, calibrate CAL, tune thresholds,
or change intervention policies in the primary local study.

## Exact deployments

| Family | Exact served ID requested | Availability checked (UTC) |
|---|---|---|
{model_rows}

No model substitution is allowed. The response-reported model ID, API request ID, and system
fingerprint are captured when the gateway exposes them; unavailable metadata are recorded as
`NOT_EXPOSED`, never inferred.

## Frozen plumbing smoke

- Calls: {payload["smoke"]["expected_calls"]} (one sequential request per family).
- Purpose: authentication, schema, parsing, token accounting, latency, and provenance only.
- System prompt SHA-256: `{payload["smoke"]["system_prompt_sha256"]}`.
- User prompt SHA-256: `{payload["smoke"]["user_prompt_sha256"]}`.
- Temperature: 0.0; maximum output tokens: 1,024; streaming: false.
- Provider-specific sampling parameters, seed, and reasoning controls: omitted.
- Smoke spend guard: CNY {payload["smoke"]["hard_ceiling_cny"]:.2f}.
- Smoke outcomes cannot alter models, prompts, tasks, or the main subset.

The plumbing-only amendment history is preserved. `RQ5-API-SMOKE-AMENDMENT-01` raised the smoke
cap from 32 to 128 after the initial Gemini call returned an HTTP-200 envelope with usage but empty
visible content. That retry reached `finish_reason=length` after 124 output tokens without the
required token. `RQ5-API-SMOKE-AMENDMENT-02` therefore raises only the smoke cap to the already
frozen main-turn cap of 1,024. Both failed calls remain compatibility failures. Scientific prompts,
models, tasks, features, metrics, and all main-run settings are unchanged.

`RQ5-API-AGENT-SMOKE-AMENDMENT-03` is likewise plumbing-only. The first DeepSeek confidence
probe returned HTTP 200 and the exact frozen model ID, consumed the full 1,024-token cap, and
exposed no visible JSON. The twelve primary agent calls remain preserved and are not rerun. Only
the four missing outcome-blind confidence probes are repeated with a 4,096-token compatibility
cap; the prompt, model, temperature, checkpoints, trace prefix, and scientific contract are
unchanged.

## Frozen main scope

- Agent: `mini_swe_agent`; 12-step and 1,200-second limits.
- Conditions: clean, ambiguous specification, retrieval degradation.
- Tasks: 20; models: 4; expected trajectories: 240.
- Temperature: 0.0; maximum output tokens per agent turn: 1,024; streaming: false.
- Task-environment network: disabled.
- Common observable black-box features only; absent log probabilities are
  `LOGPROBS_UNAVAILABLE`.
- Target-family observations are forbidden from influencing local TRAIN/CAL or any frozen
  policy.

Before the main subset, an agent-level smoke runs the single prospectively selected first task,
`{payload["agent_smoke"]["instance_id"]}`, under the clean condition for each of the four models.
These four trajectories validate the agent loop, isolated Docker environment, trace
reconstructability, four outcome-blind confidence checkpoints, and per-call accounting. Their
combined fail-closed ceiling is CNY {payload["agent_smoke"]["hard_ceiling_cny"]:.2f}; their
outcomes cannot change the frozen main matrix.

Exact public task IDs:

{task_rows}

## Retry, failure, and stopping rules

- Up to 3 attempts for timeouts, HTTP 429, and HTTP 5xx, with exponential backoff.
- Authentication, permission, invalid-request, and unavailable-model responses fail closed and
  are not retried as model outcomes.
- Provider/rate-limit/transport failures are infrastructure failures, never agent failures.
- No cross-provider or silent model fallback.
- Check cumulative estimated cost before every request and stop at CNY
  {payload["budget"]["hard_ceiling_cny"]:.2f}; never estimate unexecuted calls as spent.
- Main execution requires every plumbing cell to pass contract validation. Expansion beyond the
  frozen 240 trajectories requires a prospective protocol amendment, never outcome-driven
  continuation.

## Metrics

Prespecified: AUROC, AUPRC, Brier score, ECE, early-warning behavior, ranking consistency,
transfer degradation, stage-risk stability, abstention/selective risk, latency, tokens, and
monetary cost. Small smoke results are plumbing evidence, not empirical RQ5 findings.

## Privacy and retention

- Contract smoke contains no study data.
- Main prompts may contain only public SWE-bench issue text and public repository code permitted
  by their source licenses.
- Reviewer workbooks/labels, secrets, gold patches, hidden outcomes, hidden TEST artifacts, and
  unnecessary personal data are prohibited.
- Raw responses remain under ignored `artifacts/private/rq5_api/`; tracked ledgers contain hashes,
  token counts, timings, model metadata, status, and costs only.
- Direct-provider policies were reviewed, but this experiment uses a third-party compatible
  gateway. The gateway does not provide a sufficiently specific formal retention/training policy
  in the reviewed documentation, so upstream direct-provider guarantees are **not assumed**.
  This unresolved gateway-retention detail is mitigated by the public-only/no-sensitive-input
  rule and is recorded transparently rather than represented as zero retention.

Documentation reviewed: OpenAI API data controls, Anthropic commercial-data retention/training
guidance, Google Gemini paid-service/ZDR guidance, DeepSeek privacy policy, and the gateway model
and billing documentation. Accessed 2026-09-12 UTC.

## Provenance and accounting

- Sanitized per-call ledger: `artifacts/analysis/rq5_api/api_cost_ledger.csv`.
- Cost audit: `reports/RQ5_API_COST_AUDIT.md`.
- Private raw response envelope: `artifacts/private/rq5_api/` (git-ignored).
- Every call records run ID, family, requested/returned model ID, UTC timestamps, prompt hashes,
  tokens, cached tokens if exposed, latency, attempts, provider error class, and estimated charge.
- Actual charge is `NOT_EXPOSED` unless the gateway returns it explicitly.

## Frozen input hashes

{hashes}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze RQ5 API execution before billing")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/api_portability.yaml")
    )
    parser.add_argument(
        "--candidate", type=Path, default=Path("artifacts/api_protocol_candidate.json")
    )
    parser.add_argument(
        "--provider", type=Path, default=Path("artifacts/provider_manifest.current.json")
    )
    parser.add_argument("--budget", type=Path, default=Path("artifacts/api_budget_candidate.json"))
    parser.add_argument("--pricing", type=Path, default=Path("configs/api_pricing_snapshot.yaml"))
    parser.add_argument(
        "--secret-scan", type=Path, default=Path("artifacts/rq5_api_preflight_secret_scan.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/frozen/rq5_api_execution_protocol.json")
    )
    parser.add_argument("--report", type=Path, default=Path("reports/RQ5_API_EXECUTION_FREEZE.md"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    candidate = load_json(args.candidate)
    provider = load_json(args.provider)
    budget = load_json(args.budget)
    secret_scan = load_json(args.secret_scan)
    input_paths = [
        args.config,
        args.candidate,
        args.provider,
        args.budget,
        args.pricing,
        args.secret_scan,
        Path("external/mini-swe-agent/src/minisweagent/config/benchmarks/swebench_backticks.yaml"),
        Path("scripts/run_rq5_api_contract_smoke.py"),
        Path("scripts/run_rq5_api_mini_single.py"),
        Path("scripts/run_rq5_api_agent_smoke.py"),
        Path("scripts/recover_rq5_api_agent_smoke_probes.py"),
        Path("artifacts/study_condition_manifest.amendment02.json"),
    ]
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise SystemExit("missing freeze inputs: " + ", ".join(missing))
    errors = validate(config, candidate, provider, budget, secret_scan)
    if errors:
        raise SystemExit("; ".join(errors))

    now = datetime.now(UTC).isoformat()
    payload: dict[str, Any] = {
        "schema_version": 3,
        "status": "FROZEN",
        "protocol_id": "rq5-api-portability-v1.4",
        "frozen_at_utc": now,
        "source_git_commit": git_sha(),
        "provider_accessed_at_utc": provider["captured_at_utc"],
        "gateway": {
            "base_url": config["gateway"]["base_url"],
            "endpoint": config["gateway"]["endpoint"],
            "api_version": "NOT_EXPOSED",
            "no_model_substitution": True,
        },
        "models": config["models"],
        "smoke": {
            "expected_calls": len(config["models"]),
            "system_prompt": SMOKE_SYSTEM_PROMPT,
            "system_prompt_sha256": sha256_bytes(SMOKE_SYSTEM_PROMPT.encode()),
            "user_prompt": SMOKE_USER_PROMPT,
            "user_prompt_sha256": sha256_bytes(SMOKE_USER_PROMPT.encode()),
            "temperature": 0.0,
            "max_tokens": 1024,
            "stream": False,
            "hard_ceiling_cny": 5.0,
            "required_response": "TRACECALIB_API_SMOKE_OK",
            "amendments": [
                {
                    "id": "RQ5-API-SMOKE-AMENDMENT-01",
                    "change": "increase maximum output tokens from 32 to 128",
                    "disposition": "retry_failed_finish_reason_length",
                },
                {
                    "id": "RQ5-API-SMOKE-AMENDMENT-02",
                    "change": "increase maximum output tokens from 128 to 1024",
                    "scope": "plumbing_smoke_only",
                    "reason": (
                        "The 128-token retry ended for length without the required visible token; "
                        "1024 equals the already-frozen main-turn cap and changes no scientific "
                        "prompt, task, model, feature, metric, or main-run parameter."
                    ),
                },
            ],
        },
        "main_scope": {
            "partition": candidate["scope"]["partition"],
            "instance_ids": candidate["instance_ids"],
            "conditions": candidate["scope"]["conditions"],
            "agent": config["agent_contract"]["agent"],
            "step_limit": config["agent_contract"]["step_limit"],
            "wall_time_limit_seconds": config["agent_contract"]["wall_time_limit_seconds"],
            "expected_trajectories": candidate["scope"]["total_trajectories"],
            "prompt_template_sha256": digest(
                Path(
                    "external/mini-swe-agent/src/minisweagent/config/benchmarks/"
                    "swebench_backticks.yaml"
                )
            ),
            "operational_constraints": MAIN_OPERATIONAL_CONSTRAINTS,
            "operational_constraints_sha256": sha256_bytes(MAIN_OPERATIONAL_CONSTRAINTS.encode()),
        },
        "agent_smoke": {
            "instance_id": candidate["instance_ids"][0],
            "condition": "clean",
            "models": len(config["models"]),
            "expected_trajectories": len(config["models"]),
            "hard_ceiling_cny": 40.0,
            "probe_max_tokens": 1024,
            "compatibility_amendments": [
                {
                    "id": "RQ5-API-AGENT-SMOKE-AMENDMENT-03",
                    "family": "deepseek",
                    "failure_class": "provider_model_compatibility",
                    "trigger": (
                        "HTTP 200, exact model ID, 1024 completion tokens, empty visible content"
                    ),
                    "action": "rerun_missing_confidence_probes_only",
                    "probe_max_tokens": 4096,
                    "scientific_behavior_changed": False,
                }
            ],
            "selection": "first_frozen_instance_id_before_any_agent_api_outcome",
            "acceptance": [
                "agent_loop_terminal",
                "schema_valid_reconstructable_trace",
                "four_verbal_confidence_checkpoints",
                "exact_returned_model_identity",
                "complete_per_call_cost_ledger",
                "private_secret_scan_pass",
            ],
            "freeze_note": (
                "Prospectively frozen after the transport-contract PASS and before any API "
                "agent trajectory; selection uses the first already-frozen task ID and is not "
                "based on model outcomes."
            ),
        },
        "request_contract": config["request_contract"],
        "retry_policy": {
            "maximum_attempts": 3,
            "retryable": ["timeout", "http_429", "http_5xx"],
            "backoff_seconds": [1, 2],
            "provider_failure_disposition": "infrastructure_failure",
            "fallback": "forbidden",
        },
        "budget": {
            "expected_cny": budget["totals"]["expected_cny"],
            "p95_envelope_cny": budget["totals"]["p95_per_run_envelope_cny"],
            "hard_ceiling_cny": budget["totals"]["reserved_budget_cny"],
            "check": "before_every_request",
        },
        "privacy": {
            "contract_smoke_data": "no_study_data",
            "main_data": "public_swebench_issue_text_and_public_repository_code_only",
            "prohibited": [
                "reviewer_data",
                "credentials",
                "gold_patches",
                "hidden_outcomes",
                "hidden_test_artifacts",
                "unnecessary_personal_data",
            ],
            "gateway_retention": "NOT_FORMALLY_DOCUMENTED",
            "raw_storage": "gitignored_private_directory",
        },
        "metrics": [
            "auroc",
            "auprc",
            "brier",
            "ece",
            "early_warning",
            "ranking_consistency",
            "transfer_degradation",
            "stage_risk_stability",
            "selective_risk",
            "latency",
            "token_usage",
            "monetary_cost",
        ],
        "input_sha256": {path.as_posix(): digest(path) for path in input_paths},
    }
    write_atomic(args.out, json.dumps(payload, indent=2) + "\n")
    report = render_report(payload)
    write_atomic(args.report, report)
    report_hash = sha256_bytes(args.report.read_bytes())
    write_atomic(
        args.report.with_suffix(args.report.suffix + ".sha256"),
        f"{report_hash}  {args.report.name}\n",
    )
    print(json.dumps({"status": "FROZEN", "report_sha256": report_hash}, indent=2))


if __name__ == "__main__":
    main()
