from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CONDITIONS = ("clean", "ambiguous_specification", "retrieval_degradation")
AGENTS = ("mini_swe_agent", "agentless")
FAMILIES = ("openai", "anthropic", "deepseek", "google")
ROBUSTNESS_REPLICATES = (1, 2, 3)
SELECTION_SEED = 20260913


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _write_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _base_test_tasks(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    tasks = [
        task
        for task in manifest["tasks"]
        if task.get("partition") == "test" and not task.get("protocol_amendment_reserve")
    ]
    tasks.sort(key=lambda task: str(task["instance_id"]))
    if len(tasks) != 30 or len({task["instance_id"] for task in tasks}) != 30:
        raise ValueError("Expected 30 unique original frozen TEST tasks")
    return tasks


def _robustness_subset(tasks: list[dict[str, Any]]) -> list[str]:
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        by_repo[str(task["repo"])].append(task)
    if len(by_repo) != 4:
        raise ValueError("Expected four frozen TEST repositories")
    selected: list[str] = []
    for repo in sorted(by_repo):
        ranked = sorted(
            by_repo[repo],
            key=lambda task: _canonical_hash(
                {"selection_seed": SELECTION_SEED, "instance_id": task["instance_id"]}
            ),
        )
        if len(ranked) < 2:
            raise ValueError(f"Repository lacks two robustness candidates: {repo}")
        selected.extend(str(task["instance_id"]) for task in ranked[:2])
    return selected


def build_payload(
    *,
    api_freeze: dict[str, Any],
    task_manifest: dict[str, Any],
    smoke_audit: dict[str, Any],
    input_hashes: dict[str, str],
    source_git_commit: str,
) -> dict[str, Any]:
    if smoke_audit.get("status") != "PASS":
        raise ValueError("Four-family API agent smoke has not passed")
    tasks = _base_test_tasks(task_manifest)
    robustness = _robustness_subset(tasks)
    models = {family: api_freeze["models"][family] for family in FAMILIES}
    primary_cells = [
        {
            "run_id": f"rq5-api-main-{family}-{agent}-{condition}-{task['instance_id']}",
            "instance_id": task["instance_id"],
            "repository": task["repo"],
            "family": family,
            "model_id": models[family],
            "agent": agent,
            "condition": condition,
            "temperature": 0.0,
            "replicate": 0,
            "slice": "primary",
        }
        for task in tasks
        for condition in CONDITIONS
        for family in FAMILIES
        for agent in AGENTS
    ]
    robustness_cells = [
        {
            "run_id": (f"rq5-api-robust-{family}-{agent}-clean-r{replicate}-{instance_id}"),
            "instance_id": instance_id,
            "repository": next(
                task["repo"] for task in tasks if task["instance_id"] == instance_id
            ),
            "family": family,
            "model_id": models[family],
            "agent": agent,
            "condition": "clean",
            "temperature": 0.4,
            "replicate": replicate,
            "slice": "decoding_sensitivity",
        }
        for instance_id in robustness
        for family in FAMILIES
        for agent in AGENTS
        for replicate in ROBUSTNESS_REPLICATES
    ]
    cells = primary_cells + robustness_cells
    if len(cells) != 912 or len({cell["run_id"] for cell in cells}) != 912:
        raise ValueError("RQ5 main matrix must contain 912 unique cells")
    return {
        "schema_version": 1,
        "status": "FROZEN_NOT_LAUNCHED",
        "protocol_id": "rq5-api-main-v2.0",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "source_git_commit": source_git_commit,
        "scientific_question": (
            "Does the frozen common black-box TraceCalib representation transfer across "
            "heterogeneous API model families and compatible agent architectures?"
        ),
        "models": models,
        "agents": list(AGENTS),
        "conditions": list(CONDITIONS),
        "tasks": tasks,
        "primary_design": {
            "partition": "test",
            "task_count": len(tasks),
            "repository_counts": dict(Counter(task["repo"] for task in tasks)),
            "cells": len(primary_cells),
            "temperature": 0.0,
            "replicates": 1,
            "purpose": "cross-family, condition, repository, task, and agent portability",
        },
        "robustness_design": {
            "selection": (
                "two tasks per TEST repository selected by SHA-256 rank with a frozen seed; "
                "outcomes were not accessed"
            ),
            "selection_seed": SELECTION_SEED,
            "instance_ids": robustness,
            "task_count": len(robustness),
            "condition": "clean",
            "temperature": 0.4,
            "replicates": list(ROBUSTNESS_REPLICATES),
            "cells": len(robustness_cells),
            "purpose": "decoding sensitivity and run-to-run uncertainty stability",
        },
        "total_cells": len(cells),
        "cells": cells,
        "request_contract": {
            "max_tokens": 1024,
            "stream": False,
            "top_p": "provider_default",
            "seed": "omitted_for_cross_provider_compatibility",
            "reasoning_mode": "provider_default",
            "timeout_seconds": 180,
            "confidence_probe_max_tokens": {
                "default": 1024,
                "deepseek": 4096,
                "justification": "frozen compatibility amendment 03",
            },
        },
        "retry_policy": api_freeze["retry_policy"],
        "provider_error_policy": {
            "provider_failures_are_model_failures": False,
            "preserve_every_attempt": True,
            "rerun_only_frozen_retryable_infrastructure_failures": True,
            "fallback": "forbidden",
        },
        "stopping_rule": {
            "type": "fixed_design",
            "target_cells": len(cells),
            "outcome_based_extension": "forbidden",
            "terminal": "all cells accepted-valid or governed technical exclusions",
        },
        "cost_policy": {
            "role": "measured_result_not_sample_size_constraint",
            "runaway_duplicate_safety_ceiling_cny": 10000.0,
            "stop_for_normal_spend_growth": False,
            "track_per_call_tokens_latency_retries_and_cost": True,
        },
        "analysis": {
            "primary_metrics": api_freeze["metrics"],
            "effect_sizes": True,
            "confidence_intervals": "95_percent_cluster_bootstrap_by_task_seed_20260913",
            "multiple_comparisons": "Holm_for_prespecified_family_contrasts",
            "leave_one_family_out": True,
            "held_out_family_forbidden_from_fit_and_calibration": True,
            "access_regimes": ["local_open_weight", "proprietary_black_box"],
            "unavailable_features": "explicit_NA_never_imputed_from_white_box",
        },
        "black_box_feature_contract": {
            "verbal_uncertainty": "required",
            "self_consistency": "robustness_slice_only",
            "trajectory_signals": "required",
            "action_retrieval_signals": "required",
            "execution_repair_signals": "required",
            "process_stage_signals": "required",
            "token_logprobs": "LOGPROBS_UNAVAILABLE",
        },
        "execution_schedule": {
            "first_tranche_cells": 24,
            "first_tranche_definition": (
                "one frozen task across 3 conditions x 4 families x 2 agents"
            ),
            "scale_only_after_terminal_acceptance": True,
            "progressive_balanced_resumable_tranches": True,
        },
        "execution_gates": {
            "four_family_mini_agent_smoke": "PASS",
            "agentless_api_smoke": "NOT_STARTED",
            "internal_test_partition": "SEALED",
            "train_calibration_population_gate": "NOT_YET_REACHED",
            "main_launch_authorized": False,
            "authorization_rule": (
                "Agentless API smoke must pass and the frozen core TRAIN/CAL gate must authorize "
                "opening TEST; until then no main cell may execute"
            ),
        },
        "privacy": api_freeze["privacy"],
        "input_sha256": input_hashes,
        "manifest_sha256": _canonical_hash(cells),
    }


def render(payload: dict[str, Any]) -> str:
    model_rows = "\n".join(
        f"| {family} | `{model}` |" for family, model in payload["models"].items()
    )
    repo_rows = "\n".join(
        f"| {repo} | {count} |"
        for repo, count in sorted(payload["primary_design"]["repository_counts"].items())
    )
    return f"""# RQ5 API Main Execution Freeze

Status: **FROZEN — NOT LAUNCHED**

Frozen at (UTC): `{payload["frozen_at_utc"]}`

Protocol: `{payload["protocol_id"]}`

Manifest SHA-256: `{payload["manifest_sha256"]}`

## Scientific design

The primary design uses all 30 original frozen TEST tasks, three frozen conditions, four API
families, and both compatible agent architectures: **720 paired trajectories**. A prospectively
selected eight-task robustness slice (two tasks per TEST repository, selected by frozen SHA-256
rank without outcomes) adds three stochastic replicates at temperature 0.4 for both agents and all
families: **192 trajectories**. Total frozen design: **912 trajectories**.

| Family | Exact model ID |
|---|---|
{model_rows}

| Frozen TEST repository | Tasks |
|---|---:|
{repo_rows}

The fixed design was selected for family, repository, task, condition, agent, and decoding
coverage—not for favorable outcomes or minimum cost. Temperature-zero primary cells are not
redundantly repeated. Prompt-template perturbation is excluded because no semantically matched,
cross-agent alternate template has passed a compatibility smoke; this avoids adding a prompt-agent
confound merely for volume.

## Statistics and stopping

- Prespecified metrics: {", ".join(payload["analysis"]["primary_metrics"])}.
- Leave-one-family-out analyses keep the target family absent from fit and calibration.
- Report effect sizes, task-clustered 95% bootstrap intervals (seed 20260913), null/adverse
  findings, and Holm-adjusted prespecified family contrasts.
- Stop only when all 912 cells are accepted-valid or transparently governed as technical
  exclusions. Outcome-based expansion or early stopping is forbidden.
- Cost, latency, tokens, and retries are results. CNY 10,000 is only a runaway duplicate-call
  safety circuit breaker, not a sample-size or outcome stopping rule.

## Execution gate

**MAIN EXECUTION IS NOT AUTHORIZED YET.** Internal TEST remains sealed and the Agentless API path
has not completed its own four-family compatibility smoke. The first balanced 24-cell tranche may
launch only after both gates pass and the core TRAIN/CAL procedure authorizes opening TEST. No
main API result has been observed when this manifest was frozen.

## Feature/access contract

Verbal uncertainty, trajectory, retrieval/action, execution/repair, and process-stage signals are
required. Self-consistency is measured only in the stochastic robustness slice. Token log
probabilities are `LOGPROBS_UNAVAILABLE`; absent white-box features remain explicit N/A and are
never synthesized.

## Reproducibility

Exact task rows and all 912 run cells are stored in
`artifacts/frozen/rq5_api_main_protocol.json`. Prompts may contain only public SWE-bench issue text
and public repository code. Credentials, reviewer data, gold patches, hidden outcomes, hidden TEST
artifacts, and unnecessary personal information remain prohibited.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the publication-grade RQ5 API design")
    parser.add_argument(
        "--api-freeze",
        type=Path,
        default=Path("artifacts/frozen/rq5_api_execution_protocol.json"),
    )
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/study_task_manifest.json"))
    parser.add_argument(
        "--smoke-audit",
        type=Path,
        default=Path("artifacts/analysis/rq5_api/agent_smoke_audit.json"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/frozen/rq5_api_main_protocol.json")
    )
    parser.add_argument("--report", type=Path, default=Path("reports/RQ5_API_MAIN_FREEZE.md"))
    args = parser.parse_args()
    inputs = [
        args.api_freeze,
        args.tasks,
        args.smoke_audit,
        Path("configs/agents.yaml"),
        Path("external/mini-swe-agent/src/minisweagent/config/benchmarks/swebench_backticks.yaml"),
        Path("external/Agentless/agentless/fl/localize.py"),
        Path("external/Agentless/agentless/repair/repair.py"),
    ]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise SystemExit("Missing freeze inputs: " + ", ".join(missing))
    payload = build_payload(
        api_freeze=json.loads(args.api_freeze.read_text(encoding="utf-8")),
        task_manifest=json.loads(args.tasks.read_text(encoding="utf-8")),
        smoke_audit=json.loads(args.smoke_audit.read_text(encoding="utf-8")),
        input_hashes={path.as_posix(): _sha256(path) for path in inputs},
        source_git_commit=_git_sha(),
    )
    _write_atomic(args.out, json.dumps(payload, indent=2) + "\n")
    _write_atomic(args.report, render(payload))
    digest = _sha256(args.report)
    _write_atomic(
        args.report.with_suffix(args.report.suffix + ".sha256"), f"{digest}  {args.report.name}\n"
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "cells": payload["total_cells"],
                "manifest_sha256": payload["manifest_sha256"],
                "report_sha256": digest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
