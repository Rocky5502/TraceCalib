"""Audit RQ3 calibration readiness and prepare non-launchable candidate artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from tracecalib.control.rq3 import STAGE_ACTIONS, Action
from tracecalib.control.rq3_calibration import candidate_cost_vector, deterministic_random_seed
from tracecalib.reporting.full_study import VALID_STATUSES


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _minimum(expected: int, fraction: float) -> int:
    return math.ceil(expected * fraction)


def _logical_repository(task_id: str) -> str:
    owner_and_repo = task_id.rsplit("-", 1)[0]
    return owner_and_repo.replace("__", "/", 1)


def _check_cell_contract(cell: dict[str, Any]) -> bool:
    checks = cell.get("checks") or {}
    required = (
        "valid_run_status",
        "trace_schema_valid",
        "trace_reconstructable",
        "four_uncertainty_checkpoints",
        "checkpoint_measurements_complete",
        "black_box_feature_contract_complete",
        "future_event_leakage_check",
        "harness_result_available",
    )
    return cell.get("passed") is True and all(checks.get(name) is True for name in required)


def _partition_maps(
    tasks: dict[str, Any], replacements: dict[str, Any]
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    task_partition = {
        str(row["instance_id"]): str(row["partition"]) for row in tasks.get("tasks") or []
    }
    replacement_by_run: dict[str, dict[str, str]] = {}
    for row in replacements.get("relationships") or []:
        replacement_by_run[str(row["replacement_run_id"])] = {
            "partition": str(row["replacement_split"]),
            "logical_task_id": str(row["original_instance"]),
            "physical_task_id": str(row["replacement_instance"]),
        }
    return task_partition, replacement_by_run


def _identity(
    cell: dict[str, Any],
    task_partition: dict[str, str],
    replacement_by_run: dict[str, dict[str, str]],
) -> dict[str, str]:
    run_id = str(cell["run_id"])
    physical = str(cell["instance_id"])
    replacement = replacement_by_run.get(run_id)
    if replacement:
        return {
            "partition": replacement["partition"],
            "logical_task_id": replacement["logical_task_id"],
            "physical_task_id": physical,
        }
    if physical not in task_partition:
        raise ValueError(f"No frozen partition provenance for {run_id}")
    return {
        "partition": task_partition[physical],
        "logical_task_id": physical,
        "physical_task_id": physical,
    }


def _expected_population(
    plan: dict[str, Any],
    task_partition: dict[str, str],
    replacement_by_run: dict[str, dict[str, str]],
) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    for cell in plan.get("cells") or []:
        identity = _identity(cell, task_partition, replacement_by_run)
        if identity["partition"] not in {"train", "calibration"}:
            continue
        rows.append(
            identity
            | {
                "model_agent": f"{cell['model_key']}::{cell['agent_id']}",
                "condition": str(cell["condition"]),
                "repository": _logical_repository(identity["logical_task_id"]),
            }
        )
    return {
        partition: {
            "runs": sum(row["partition"] == partition for row in rows),
            "logical_tasks": len(
                {row["logical_task_id"] for row in rows if row["partition"] == partition}
            ),
            "repositories": sorted(
                {row["repository"] for row in rows if row["partition"] == partition}
            ),
            "model_agent_pairs": sorted(
                {row["model_agent"] for row in rows if row["partition"] == partition}
            ),
            "conditions": sorted(
                {row["condition"] for row in rows if row["partition"] == partition}
            ),
        }
        for partition in ("train", "calibration")
    }


def _eligible_runs(
    audit_paths: list[Path],
    runs_root: Path,
    task_partition: dict[str, str],
    replacement_by_run: dict[str, dict[str, str]],
    *,
    plan: dict[str, Any],
    accepted_manifest_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    seen: set[str] = set()
    skipped: Counter[str] = Counter()
    sources: list[dict[str, str]] = []
    sealed_test_cells_skipped = 0
    audited_run_ids: set[str] = set()
    for path in audit_paths:
        audit = _load_json(path)
        audit_status = str(audit.get("status"))
        if audit_status == "PASS":
            audit_cells = list(audit.get("cells") or [])
        elif audit_status == "PASS_WITH_GOVERNED_TECHNICAL_EXCLUSION":
            audit_cells = list(audit.get("eligible_cells") or [])
            accounting = audit.get("accounting") or {}
            if (
                int(accounting.get("accepted_valid_observations", -1)) != len(audit_cells)
                or int(accounting.get("governed_technical_exclusions", -1)) < 1
            ):
                raise ValueError("governed acceptance audit accounting is inconsistent")
        else:
            skipped["non_passing_acceptance_audit"] += 1
            continue
        sources.append(
            {"path": str(path), "sha256": _sha256(path), "status": audit_status}
        )
        for cell in audit_cells:
            run_id = str(cell["run_id"])
            if run_id in audited_run_ids:
                raise ValueError(f"duplicate accepted run across audits: {run_id}")
            audited_run_ids.add(run_id)
            identity = _identity(cell, task_partition, replacement_by_run)
            if identity["partition"] == "test":
                # Partition is resolved before any run record or evaluation is opened.
                sealed_test_cells_skipped += 1
                continue
            if identity["partition"] not in {"train", "calibration"}:
                raise ValueError("RQ3 calibration accepts train/calibration partitions only")
            if run_id in seen:
                raise ValueError(f"duplicate accepted run across audits: {run_id}")
            seen.add(run_id)
            if not _check_cell_contract(cell):
                skipped["failed_cell_contract"] += 1
                continue
            run_dir = runs_root / run_id
            record_path = run_dir / "run_record.json"
            evaluation_path = run_dir / "evaluation" / "summary.json"
            if not record_path.is_file() or not evaluation_path.is_file():
                skipped["missing_record_or_evaluation"] += 1
                continue
            record = _load_json(record_path)
            evaluation = _load_json(evaluation_path)
            if str(record.get("status")) not in VALID_STATUSES:
                skipped["invalid_run_status"] += 1
                continue
            if str(record.get("run_id")) != run_id or str(record.get("task_id")) != identity[
                "physical_task_id"
            ]:
                skipped["identity_mismatch"] += 1
                continue
            eligible.append(
                {
                    "run_id": run_id,
                    **identity,
                    "repository": str(record["repository"]),
                    "model_key": str(cell["model_key"]),
                    "agent_id": str(cell["agent_id"]),
                    "condition": str(cell["condition"]),
                    "seed": int(record["seed"]),
                    "status": str(record["status"]),
                    "resolved": bool(evaluation.get("resolved")),
                    "input_tokens": int(record.get("input_tokens") or 0),
                    "output_tokens": int(record.get("output_tokens") or 0),
                    "tests": int(record.get("tests_run") or 0),
                    "wall_seconds": float(record.get("wall_seconds") or 0),
                    "provider_cost_usd": float(record.get("estimated_cost_usd") or 0),
                    "local_gpu_seconds": record.get("local_gpu_seconds"),
                    "local_cpu_seconds": record.get("local_cpu_seconds"),
                    "run_record_sha256": _sha256(record_path),
                    "evaluation_sha256": _sha256(evaluation_path),
                }
            )

    accepted_source: dict[str, Any] | None = None
    carry_forward_added: list[str] = []
    if accepted_manifest_path is not None:
        accepted_manifest = _load_json(accepted_manifest_path)
        if accepted_manifest.get("status") != "FROZEN_ACCEPTED_INPUT_SET":
            raise ValueError("accepted manifest must be a frozen accepted input set")
        accepted_ids = list(map(str, accepted_manifest.get("run_ids") or []))
        if len(accepted_ids) != len(set(accepted_ids)) or len(accepted_ids) != int(
            accepted_manifest.get("accepted_valid_run_count", -1)
        ):
            raise ValueError("accepted manifest run accounting is inconsistent")
        carry_forward = list(map(str, accepted_manifest.get("carry_forward_run_ids") or []))
        if not set(carry_forward).issubset(set(accepted_ids)):
            raise ValueError("carry-forward runs are absent from accepted manifest run IDs")
        plan_by_run = {str(cell["run_id"]): cell for cell in plan.get("cells") or []}
        for run_id in carry_forward:
            if run_id in audited_run_ids:
                continue
            cell = plan_by_run.get(run_id)
            if cell is None:
                raise ValueError(f"carry-forward run is absent from frozen plan: {run_id}")
            identity = _identity(cell, task_partition, replacement_by_run)
            if identity["partition"] == "test":
                sealed_test_cells_skipped += 1
                continue
            if identity["partition"] not in {"train", "calibration"}:
                raise ValueError("RQ3 calibration accepts train/calibration partitions only")
            run_dir = runs_root / run_id
            record_path = run_dir / "run_record.json"
            evaluation_path = run_dir / "evaluation" / "summary.json"
            if not record_path.is_file() or not evaluation_path.is_file():
                raise ValueError(f"accepted carry-forward evidence is missing: {run_id}")
            record = _load_json(record_path)
            evaluation = _load_json(evaluation_path)
            if str(record.get("status")) not in VALID_STATUSES:
                raise ValueError(f"accepted carry-forward run has invalid status: {run_id}")
            if str(record.get("run_id")) != run_id or str(record.get("task_id")) != identity[
                "physical_task_id"
            ]:
                raise ValueError(f"accepted carry-forward identity mismatch: {run_id}")
            eligible.append(
                {
                    "run_id": run_id,
                    **identity,
                    "repository": str(record["repository"]),
                    "model_key": str(cell["model_key"]),
                    "agent_id": str(cell["agent_id"]),
                    "condition": str(cell["condition"]),
                    "seed": int(record["seed"]),
                    "status": str(record["status"]),
                    "resolved": bool(evaluation.get("resolved")),
                    "input_tokens": int(record.get("input_tokens") or 0),
                    "output_tokens": int(record.get("output_tokens") or 0),
                    "tests": int(record.get("tests_run") or 0),
                    "wall_seconds": float(record.get("wall_seconds") or 0),
                    "provider_cost_usd": float(record.get("estimated_cost_usd") or 0),
                    "local_gpu_seconds": record.get("local_gpu_seconds"),
                    "local_cpu_seconds": record.get("local_cpu_seconds"),
                    "run_record_sha256": _sha256(record_path),
                    "evaluation_sha256": _sha256(evaluation_path),
                }
            )
            carry_forward_added.append(run_id)
        accepted_source = {
            "path": str(accepted_manifest_path),
            "sha256": _sha256(accepted_manifest_path),
            "accepted_valid_run_count": len(accepted_ids),
            "carry_forward_train_calibration_added": carry_forward_added,
        }
    eligible.sort(key=lambda row: str(row["run_id"]))
    return eligible, {
        "passing_audit_sources": sources,
        "accepted_manifest": accepted_source,
        "sealed_test_cells_skipped_without_opening_run_outcomes": sealed_test_cells_skipped,
        "skipped": dict(skipped),
    }


def _population_status(
    expected: dict[str, Any], eligible: list[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    valid_fraction = float(config["minimum_valid_fraction"])
    task_fraction = float(config["minimum_logical_task_fraction"])
    result: dict[str, Any] = {}
    for partition in ("train", "calibration"):
        rows = [row for row in eligible if row["partition"] == partition]
        observed = {
            "runs": len(rows),
            "logical_tasks": len({row["logical_task_id"] for row in rows}),
            "repositories": sorted({row["repository"] for row in rows}),
            "model_agent_pairs": sorted(
                {f"{row['model_key']}::{row['agent_id']}" for row in rows}
            ),
            "conditions": sorted({row["condition"] for row in rows}),
            "outcome_classes": sorted({bool(row["resolved"]) for row in rows}),
        }
        requirements = {
            "minimum_runs": _minimum(int(expected[partition]["runs"]), valid_fraction),
            "minimum_logical_tasks": _minimum(
                int(expected[partition]["logical_tasks"]), task_fraction
            ),
            "repositories": expected[partition]["repositories"],
            "model_agent_pairs": expected[partition]["model_agent_pairs"],
            "conditions": expected[partition]["conditions"],
            "outcome_classes": [False, True],
        }
        checks = {
            "minimum_runs": observed["runs"] >= requirements["minimum_runs"],
            "minimum_logical_tasks": observed["logical_tasks"]
            >= requirements["minimum_logical_tasks"],
            "all_repositories": observed["repositories"] == requirements["repositories"],
            "all_model_agent_pairs": observed["model_agent_pairs"]
            == requirements["model_agent_pairs"],
            "all_conditions": observed["conditions"] == requirements["conditions"],
            "both_outcome_classes": observed["outcome_classes"]
            == requirements["outcome_classes"],
        }
        result[partition] = {
            "expected": expected[partition],
            "requirements": requirements,
            "observed": observed,
            "checks": checks,
            "ready": all(checks.values()),
        }
    return result


def _smoke_manifest(eligible: list[dict[str, Any]], protocol_id: str) -> dict[str, Any]:
    calibration = [row for row in eligible if row["partition"] == "calibration"]
    sources: dict[str, dict[str, Any]] = {}
    for agent in ("mini_swe_agent", "agentless"):
        candidates = [row for row in calibration if row["agent_id"] == agent]
        if candidates:
            sources[agent] = min(
                candidates,
                key=lambda row: hashlib.sha256(str(row["run_id"]).encode()).hexdigest(),
            )
    actions = sorted(
        {
            Action.FIXED_RETRY.value,
            Action.TEST_FAILURE_REPAIR.value,
            Action.ABSTAIN.value,
            Action.GENERIC_RETRY.value,
            *(directive.action.value for directive in STAGE_ACTIONS.values()),
        }
    )
    cells: list[dict[str, Any]] = []
    for agent, source in sorted(sources.items()):
        for action in actions:
            execution_required = action != Action.ABSTAIN.value
            supported = not (agent == "agentless" and action == Action.REPLAN.value)
            execution_blockers = [
                "real_adapter_action_smoke_not_executed",
                "full_study_execution_or_acceptance_recovery_must_remain_untouched",
            ]
            if not supported:
                execution_blockers.insert(0, "agentless_action_unsupported")
            cells.append(
                {
                    "smoke_id": f"rq3-smoke-{agent}-{action}",
                    "source_run_id": source["run_id"],
                    "logical_task_id": source["logical_task_id"],
                    "partition": "calibration",
                    "agent_id": agent,
                    "action": action,
                    "execution_required": execution_required,
                    "launchable": False,
                    "preflight_status": (
                        "STATIC_CONTRACT_ONLY" if not execution_required else "BLOCKED"
                    ),
                    "hook_implemented": supported,
                    "blockers": [] if not execution_required else execution_blockers,
                }
            )
    return {
        "schema_version": "rq3-paired-smoke-v1",
        "status": "PREFLIGHT_BLOCKED",
        "protocol_dependency": protocol_id,
        "source_partition": "calibration",
        "sealed_test_outcomes_opened": False,
        "real_smokes_executed": 0,
        "selected_source_runs": {
            key: value["run_id"] for key, value in sorted(sources.items())
        },
        "cells": cells,
    }


def build(
    *,
    config_path: Path,
    plan_path: Path,
    tasks_path: Path,
    replacements_path: Path,
    audit_paths: list[Path],
    runs_root: Path,
    accepted_manifest_path: Path | None = None,
    risk_predictions_path: Path | None = None,
    stage_correctness_path: Path | None = None,
    calibration_signals_audit_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    plan = _load_json(plan_path)
    tasks = _load_json(tasks_path)
    replacements = _load_json(replacements_path)
    if plan.get("status") != "READY" or int(plan.get("requested_cells", 0)) != 1440:
        raise ValueError("RQ3 readiness requires the frozen READY 1,440-cell baseline plan")
    if tasks.get("status") != "FROZEN" or replacements.get("status") != "FROZEN":
        raise ValueError("task and replacement manifests must be frozen")
    task_partition, replacement_by_run = _partition_maps(tasks, replacements)
    expected = _expected_population(plan, task_partition, replacement_by_run)
    eligible, audit_summary = _eligible_runs(
        audit_paths,
        runs_root,
        task_partition,
        replacement_by_run,
        plan=plan,
        accepted_manifest_path=accepted_manifest_path,
    )
    populations = _population_status(
        expected, eligible, dict(config["calibration_readiness"])
    )
    population_ready = all(value["ready"] for value in populations.values())
    protocol_id = str(config["protocol_dependency"])
    seed = deterministic_random_seed(
        protocol_id, str(config["candidate_selection"]["random_seed_domain"])
    )
    cost = candidate_cost_vector(eligible)
    missing_cost_dimensions = set(cost["unavailable_dimensions"]).intersection(
        {"local_gpu_seconds", "local_cpu_seconds"}
    )
    blockers: list[str] = []
    if not populations["train"]["ready"]:
        blockers.append("minimum_train_population_not_met")
    if not populations["calibration"]["ready"]:
        blockers.append("minimum_calibration_population_not_met")
    signals_ready = False
    if (
        risk_predictions_path is not None
        and stage_correctness_path is not None
        and calibration_signals_audit_path is not None
        and risk_predictions_path.is_file()
        and stage_correctness_path.is_file()
        and calibration_signals_audit_path.is_file()
    ):
        signals_audit = _load_json(calibration_signals_audit_path)
        risk_rows = pd.read_parquet(risk_predictions_path)
        stage_rows = pd.read_parquet(stage_correctness_path)
        signals_ready = (
            signals_audit.get("status") == "PASS"
            and signals_audit.get("sealed_test_outcomes_opened") is False
            and signals_audit.get("fit_or_calibration_performed") is False
            and int(signals_audit.get("risk_rows", 0)) == 238
            and int(signals_audit.get("stage_rows", 0)) == 43
            and len(risk_rows) == 238
            and len(stage_rows) == 43
            and set(risk_rows["partition"].astype(str)) == {"calibration"}
            and set(stage_rows["partition"].astype(str)) == {"calibration"}
            and not risk_rows["run_id"].duplicated().any()
            and not stage_rows["run_id"].duplicated().any()
        )
    if not signals_ready:
        blockers.append("train_fit_calibration_prediction_artifact_absent")
        blockers.append("stage_correctness_calibration_labels_absent")
    if missing_cost_dimensions:
        blockers.append("local_gpu_and_cpu_seconds_not_recorded_per_baseline_run")
    blockers.append("real_adapter_action_smokes_not_executed")
    generated = datetime.now(UTC).isoformat()
    readiness = {
        "schema_version": "rq3-calibration-readiness-v1",
        "generated_at_utc": generated,
        "status": "READY" if not blockers else "BLOCKED",
        "protocol_dependency": protocol_id,
        "sealed_test_outcomes_opened": False,
        "test_outcome_fields_used": [],
        "eligible_train_calibration_run_count": len(eligible),
        "population_ready": population_ready,
        "populations": populations,
        "acceptance_audits": audit_summary,
        "blockers": blockers,
        "inputs": {
            "config": {"path": str(config_path), "sha256": _sha256(config_path)},
            "plan": {"path": str(plan_path), "sha256": _sha256(plan_path)},
            "tasks": {"path": str(tasks_path), "sha256": _sha256(tasks_path)},
            "replacements": {
                "path": str(replacements_path),
                "sha256": _sha256(replacements_path),
            },
            "calibration_signals": (
                {
                    "audit": {
                        "path": str(calibration_signals_audit_path),
                        "sha256": _sha256(calibration_signals_audit_path),
                    },
                    "risk_predictions": {
                        "path": str(risk_predictions_path),
                        "sha256": _sha256(risk_predictions_path),
                    },
                    "stage_correctness": {
                        "path": str(stage_correctness_path),
                        "sha256": _sha256(stage_correctness_path),
                    },
                }
                if signals_ready
                else None
            ),
        },
    }
    candidates = {
        "schema_version": "rq3-calibration-candidate-v1",
        "generated_at_utc": generated,
        "status": "BLOCKED_NOT_FROZEN",
        "protocol_dependency": protocol_id,
        "sealed_test_outcomes_opened": False,
        "test_outcome_fields_used": [],
        "eligible_run_count": len(eligible),
        "candidate_grids": {
            key: value
            for key, value in config["candidate_selection"].items()
            if key.endswith("_grid")
        },
        "candidate_parameters": {
            "risk_threshold": None,
            "final_confidence_threshold": None,
            "stage_confidence_threshold": None,
            "random_matched_budget_intervention_rate": None,
            "random_matched_budget_seed": seed,
            "cost_vector": cost,
            "matched_budget_relative_tolerance": config["cost_contract"][
                "matched_budget_relative_tolerance"
            ],
        },
        "selection_contract": config["candidate_selection"],
        "freeze_allowed": False,
        "blockers": blockers,
    }
    return readiness, candidates, _smoke_manifest(eligible, protocol_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/rq3.yaml"))
    parser.add_argument(
        "--plan", type=Path, default=Path("artifacts/full_study_plan.amendment02.json")
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.amendment02.json")
    )
    parser.add_argument(
        "--replacements",
        type=Path,
        default=Path("artifacts/frozen/full_replacement_manifest.json"),
    )
    parser.add_argument("--audit", action="append", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--accepted-manifest",
        type=Path,
        default=Path("artifacts/analysis/accepted_valid_966/accepted_run_manifest.json"),
    )
    parser.add_argument(
        "--risk-predictions",
        type=Path,
        default=Path("artifacts/rq3/calibration_risk_predictions.966.parquet"),
    )
    parser.add_argument(
        "--stage-correctness",
        type=Path,
        default=Path("artifacts/rq3/calibration_stage_correctness.966.parquet"),
    )
    parser.add_argument(
        "--calibration-signals-audit",
        type=Path,
        default=Path("artifacts/rq3/calibration_signals_audit.966.json"),
    )
    parser.add_argument(
        "--readiness-out", type=Path, default=Path("artifacts/rq3/calibration_readiness.json")
    )
    parser.add_argument(
        "--candidate-out", type=Path, default=Path("artifacts/rq3/calibration_candidate.json")
    )
    parser.add_argument(
        "--smoke-out", type=Path, default=Path("artifacts/rq3/paired_smoke_manifest.candidate.json")
    )
    args = parser.parse_args()
    audits = args.audit or sorted(
        Path("artifacts").glob("full_study_tranche_*_acceptance_audit.json")
    )
    readiness, candidate, smoke = build(
        config_path=args.config,
        plan_path=args.plan,
        tasks_path=args.tasks,
        replacements_path=args.replacements,
        audit_paths=audits,
        runs_root=args.runs,
        accepted_manifest_path=(
            args.accepted_manifest if args.accepted_manifest.is_file() else None
        ),
        risk_predictions_path=args.risk_predictions,
        stage_correctness_path=args.stage_correctness,
        calibration_signals_audit_path=args.calibration_signals_audit,
    )
    for path, value in (
        (args.readiness_out, readiness),
        (args.candidate_out, candidate),
        (args.smoke_out, smoke),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": readiness["status"],
                "eligible_runs": readiness["eligible_train_calibration_run_count"],
                "population_ready": readiness["population_ready"],
                "smokes_executed": smoke["real_smokes_executed"],
            }
        )
    )


if __name__ == "__main__":
    main()
