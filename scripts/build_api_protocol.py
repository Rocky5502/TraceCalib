from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(
    config: dict[str, Any],
    task_manifest: dict[str, Any],
    provider_manifest: dict[str, Any],
    budget: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    subset = task_manifest["api_subset"]
    ids = list(subset["instance_ids"])
    if len(ids) != int(config["subset"]["tasks"]) or len(ids) != len(set(ids)):
        errors.append("API task count or uniqueness does not match the request contract")
    tasks = {item["instance_id"]: item for item in task_manifest["tasks"]}
    if any(tasks[instance_id]["partition"] != "test" for instance_id in ids):
        errors.append("Every API task must remain in the sealed test partition")
    for condition in ("ambiguous_specification", "retrieval_degradation"):
        condition_ids = set(task_manifest["condition_subsets"][condition])
        if not set(ids).issubset(condition_ids):
            errors.append(f"API subset is not fully paired for {condition}")

    available = provider_manifest.get("candidate_endpoints", {})
    for family, model_id in config["models"].items():
        endpoint = available.get(family, {})
        if endpoint.get("model_id") != model_id or not endpoint.get("exact_id_available"):
            errors.append(f"Exact API model is unavailable: {family}/{model_id}")

    expected_total = (
        int(config["subset"]["tasks"])
        * len(config["subset"]["conditions"])
        * len(config["models"])
    )
    if expected_total != int(config["subset"]["total_trajectories"]):
        errors.append("API trajectory total is inconsistent")
    if expected_total != int(budget["scope"]["total_trajectories"]):
        errors.append("Budget scope does not match the API request contract")
    if float(config["budget"]["hard_ceiling_cny"]) != float(
        budget["totals"]["reserved_budget_cny"]
    ):
        errors.append("Hard budget ceiling does not match the budget artifact")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the frozen-candidate API protocol")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/api_portability.yaml")
    )
    parser.add_argument(
        "--task-manifest",
        type=Path,
        default=Path("artifacts/study_task_manifest.json"),
    )
    parser.add_argument(
        "--provider-manifest", type=Path, default=Path("artifacts/provider_manifest.json")
    )
    parser.add_argument(
        "--budget", type=Path, default=Path("artifacts/api_budget_candidate.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/api_protocol_candidate.json")
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    task_manifest = load_json(args.task_manifest)
    provider_manifest = load_json(args.provider_manifest)
    budget = load_json(args.budget)
    errors = validate(config, task_manifest, provider_manifest, budget)
    if errors:
        raise SystemExit("; ".join(errors))

    payload = {
        "schema_version": 1,
        "status": "CANDIDATE_NONEXECUTABLE_PENDING_PROTOCOL_FREEZE",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_sha(),
        "inputs": {
            str(path).replace("\\", "/"): digest(path)
            for path in (args.config, args.task_manifest, args.provider_manifest, args.budget)
        },
        "models": config["models"],
        "request_contract": config["request_contract"],
        "agent_contract": config["agent_contract"],
        "scope": config["subset"],
        "instance_ids": task_manifest["api_subset"]["instance_ids"],
        "budget": config["budget"],
        "execution_gates": config["execution_gates"],
        "validation": {
            "passed": True,
            "exact_model_ids_available": True,
            "repository_partition": "test",
            "paired_conditions": True,
            "billable_generation_calls_executed": False,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["validation"], indent=2))


if __name__ == "__main__":
    main()
