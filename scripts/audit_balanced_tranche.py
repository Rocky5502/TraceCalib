from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.features import CHECKPOINTS, extract_prefix_features, read_trace
from tracecalib.instrumentation.schema import TraceEvent

VALID_STATUSES = {"completed_valid_success", "completed_valid_agent_failure"}
STRONG_SECRET_PATTERNS = {
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    "assigned_secret": re.compile(
        r"\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|DEEPSEEK_API_KEY|GEMINI_API_KEY|"
        r"SILICONFLOW_API_KEY|HF_TOKEN)"
        r"\s*=\s*[^.\s][^\s]{7,}",
        re.IGNORECASE,
    ),
}


def _load(path: Path) -> dict[str, Any]:
    # PowerShell's JSON writers may include a UTF-8 BOM. Accept it without
    # changing the underlying immutable execution metadata.
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes_under(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _secret_scan(paths: list[Path]) -> dict[str, Any]:
    findings: list[dict[str, str]] = []
    scanned = 0
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in {
            ".json",
            ".jsonl",
            ".log",
            ".md",
            ".csv",
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        for label, pattern in STRONG_SECRET_PATTERNS.items():
            if pattern.search(text):
                findings.append({"path": path.as_posix(), "pattern": label})
    return {"files_scanned": scanned, "finding_count": len(findings), "findings": findings}


def _gpu_samples(values: list[str]) -> dict[str, int]:
    samples: dict[str, int] = {}
    for value in values:
        key, separator, raw = value.partition("=")
        if not separator or not key or int(raw) <= 0:
            raise ValueError(f"Expected MODEL_KEY=POSITIVE_MIB: {value}")
        samples[key] = int(raw)
    return samples


def _gpu_observations(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {"sample_count": 0, "source": str(path)}
    memory = [int(row["memory_used_mib"].strip()) for row in rows]
    temperatures = [int(row["temperature_c"].strip()) for row in rows]
    utilization = [int(row["utilization_percent"].strip()) for row in rows]
    return {
        "source": str(path),
        "sample_count": len(rows),
        "first_sampled_at_utc": rows[0]["sampled_at_utc"],
        "last_sampled_at_utc": rows[-1]["sampled_at_utc"],
        "gpu_name": rows[0]["gpu_name"].strip(),
        "memory_total_mib": int(rows[0]["memory_total_mib"].strip()),
        "memory_used_mib": {
            "minimum": min(memory),
            "maximum": max(memory),
            "mean": sum(memory) / len(memory),
        },
        "temperature_c": {
            "minimum": min(temperatures),
            "maximum": max(temperatures),
            "mean": sum(temperatures) / len(temperatures),
        },
        "utilization_percent": {
            "minimum": min(utilization),
            "maximum": max(utilization),
            "mean": sum(utilization) / len(utilization),
        },
        "interpretation": (
            "Periodic observations; maximum is a sampled maximum, not a claimed absolute peak."
        ),
    }


def audit_cell(cell: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    record_path = run_dir / "run_record.json"
    trace_path = run_dir / "normalized_trace.jsonl"
    summary_path = run_dir / "evaluation" / "summary.json"
    record = _load(record_path) if record_path.is_file() else {}
    status = str(record.get("status") or "missing")
    record_status_valid = status in VALID_STATUSES
    summary = _load(summary_path) if summary_path.is_file() else {}
    events: list[TraceEvent] = []
    trace_error: str | None = None
    feature_error: str | None = None
    feature_rows = 0
    feature_names: set[str] = set()
    try:
        events = read_trace(trace_path)
        if not events:
            raise ValueError("empty normalized trace")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        trace_error = f"{type(exc).__name__}: {exc}"
    if events:
        try:
            for checkpoint in CHECKPOINTS:
                row = extract_prefix_features(events, checkpoint)
                feature_names.update(row)
                feature_rows += 1
        except (KeyError, TypeError, ValueError) as exc:
            feature_error = f"{type(exc).__name__}: {exc}"

    response_events = [
        event
        for event in events
        if event.model_response_ref and not event.metadata.get("measurement_only")
    ]
    probe_events = [event for event in events if event.event_type == "uncertainty_probe"]
    attachment = record.get("uncertainty_attachment") or {}
    coverage = record.get("uncertainty_coverage") or {}
    checks = {
        "valid_run_status": record_status_valid,
        "trace_schema_valid": trace_error is None,
        "trace_reconstructable": bool(events)
        and len(response_events) + len(probe_events)
        == int(attachment.get("response_events", -1)),
        "response_measurements_complete": int(
            attachment.get("missing_response_events", -1)
        )
        == 0,
        "token_metrics_complete": int(coverage.get("missing_token_metric_events", -1))
        == 0,
        "four_uncertainty_checkpoints": len(probe_events) == 4
        and int(record.get("confidence_probe_count", 0)) == 4,
        "checkpoint_measurements_complete": int(
            coverage.get("incomplete_checkpoint_probe_events", -1)
        )
        == 0,
        "black_box_feature_contract_complete": feature_error is None
        and feature_rows == len(CHECKPOINTS),
        "future_event_leakage_check": feature_error is None
        and feature_rows == len(CHECKPOINTS),
        "harness_result_available": record_status_valid
        and bool(summary)
        and summary.get("harness_error") is False,
    }
    accepted_valid = all(checks.values())
    return {
        "run_id": str(cell["run_id"]),
        "instance_id": str(cell["instance_id"]),
        "model_key": str(cell["model_key"]),
        "agent_id": str(cell["agent_id"]),
        "condition": str(cell["condition"]),
        "status": status,
        "valid": accepted_valid,
        "record_status_valid": record_status_valid,
        "resolved": bool(summary.get("resolved")) if accepted_valid else None,
        "wall_seconds": float(record.get("wall_seconds") or 0.0),
        "trace_event_count": len(events),
        "genuine_response_events": len(response_events),
        "checkpoint_probe_events": len(probe_events),
        "feature_rows": feature_rows,
        "feature_names": sorted(feature_names),
        "trace_error": trace_error,
        "feature_error": feature_error,
        "infrastructure_reason": record.get("infrastructure_reason"),
        "record_sha256": _sha256(record_path) if record_path.is_file() else None,
        "trace_sha256": _sha256(trace_path) if trace_path.is_file() else None,
        "harness_sha256": _sha256(summary_path) if summary_path.is_file() else None,
        "checks": checks,
        "passed": accepted_valid,
    }


def audit(
    plan_path: Path,
    runs_root: Path,
    gpu_samples_mib: dict[str, int] | None = None,
    execution_started_at: datetime | None = None,
    gpu_observations: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plan = _load(plan_path)
    tranche = plan.get("tranche_selection") or {}
    selected_ids = [str(value) for value in tranche.get("run_ids") or []]
    selection_source = "tranche_selection.run_ids"
    if not selected_ids and str(plan.get("tranche_id", "")).endswith("tranche-02"):
        # Amendment 01 froze tranche 02 by moving its 18 selected cells to the
        # front of the immutable 1,440-cell plan. Accept that explicit ordering
        # when the convenience run_ids index is absent.
        selected_ids = [str(cell["run_id"]) for cell in (plan.get("cells") or [])[:18]]
        selection_source = "frozen_tranche_02_front_18"
    by_id = {str(cell["run_id"]): cell for cell in plan.get("cells") or []}
    selected = [by_id[run_id] for run_id in selected_ids if run_id in by_id]
    cells = [audit_cell(cell, runs_root / str(cell["run_id"])) for cell in selected]
    file_paths = [
        path for cell in cells for path in (runs_root / cell["run_id"]).rglob("*")
    ]
    secrets = _secret_scan(file_paths)
    pairs = {(cell["model_key"], cell["agent_id"]) for cell in cells}
    conditions = {cell["condition"] for cell in cells}
    declared_conditions = set(tranche.get("conditions") or [])
    duplicate_plan_ids = [
        run_id for run_id, count in Counter(selected_ids).items() if count > 1
    ]
    duplicate_record_ids = [
        run_id
        for run_id, count in Counter(cell["run_id"] for cell in cells).items()
        if count > 1
    ]
    valid = sum(cell["valid"] for cell in cells)
    successes = sum(cell["valid"] and cell["resolved"] is True for cell in cells)
    agent_failures = sum(
        cell["valid"] and cell["resolved"] is False for cell in cells
    )
    infrastructure_failures = sum(
        not cell["valid"] and cell["status"] != "missing" for cell in cells
    )
    partial_or_aborted = sum(cell["status"] == "missing" for cell in cells)
    timestamps = [
        datetime.fromisoformat(str(_load(runs_root / cell["run_id"] / "run_record.json")[key]))
        for cell in cells
        for key in ("requested_at_utc", "completed_at_utc")
        if (runs_root / cell["run_id"] / "run_record.json").is_file()
    ]
    elapsed = (max(timestamps) - min(timestamps)).total_seconds() if timestamps else 0.0
    artifact_bytes = sum(
        _bytes_under(runs_root / cell["run_id"])
        for cell in cells
        if (runs_root / cell["run_id"]).is_dir()
    )
    runtime_by_pair: dict[str, dict[str, float | int]] = {}
    for model_key, agent_id in sorted(pairs):
        pair_cells = [
            cell
            for cell in cells
            if cell["model_key"] == model_key and cell["agent_id"] == agent_id
        ]
        durations = [float(cell["wall_seconds"]) for cell in pair_cells]
        runtime_by_pair[f"{model_key}::{agent_id}"] = {
            "cells": len(durations),
            "sum_wall_seconds": sum(durations),
            "mean_wall_seconds": sum(durations) / len(durations) if durations else 0.0,
            "min_wall_seconds": min(durations) if durations else 0.0,
            "max_wall_seconds": max(durations) if durations else 0.0,
        }
    new_execution_cells: list[dict[str, Any]] = []
    if execution_started_at is not None:
        for cell in cells:
            record_path = runs_root / cell["run_id"] / "run_record.json"
            if not record_path.is_file():
                continue
            requested_at = _load(record_path).get("requested_at_utc")
            if requested_at and datetime.fromisoformat(str(requested_at)) >= execution_started_at:
                new_execution_cells.append(cell)
    new_execution_artifact_bytes = sum(
        _bytes_under(runs_root / cell["run_id"])
        for cell in new_execution_cells
        if (runs_root / cell["run_id"]).is_dir()
    )
    expected_cells = int(tranche.get("requested_cells") or len(selected_ids))
    acceptance_checks = {
        "requested_count_matches_plan": len(selected_ids) == expected_cells
        and len(selected) == expected_cells,
        "all_requested_cells_terminal": len(cells) == expected_cells
        and all(cell["status"] != "missing" for cell in cells),
        "all_requested_cells_valid": valid == expected_cells,
        "all_six_model_agent_pairs": len(pairs) == 6,
        "declared_conditions_match": (
            conditions == declared_conditions if declared_conditions else len(conditions) == 3
        ),
        "all_cell_contracts_pass": len(cells) == expected_cells
        and all(cell["passed"] for cell in cells),
        "run_accounting_consistent": len(cells)
        == valid + infrastructure_failures + partial_or_aborted,
        "no_duplicate_runs": not duplicate_plan_ids and not duplicate_record_ids,
        "leakage_checks_pass": all(
            cell["checks"]["future_event_leakage_check"] for cell in cells
        ),
        "secret_scan_pass": secrets["finding_count"] == 0,
    }
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tranche_kind": tranche.get("kind") or plan.get("tranche_id"),
        "selection_source": selection_source,
        "status": "PASS" if all(acceptance_checks.values()) else "FAIL",
        "accounting": {
            "requested": len(selected_ids),
            "completed_terminal_records": sum(
                cell["status"] != "missing" for cell in cells
            ),
            "valid": valid,
            "resolved_success": successes,
            "valid_agent_failure": agent_failures,
            "infrastructure_or_trace_failure": infrastructure_failures,
            "partial_or_aborted": partial_or_aborted,
        },
        "coverage": {
            "model_agent_pairs": sorted(f"{model}::{agent}" for model, agent in pairs),
            "conditions": sorted(conditions),
            "checkpoint_feature_rows": sum(cell["feature_rows"] for cell in cells),
        },
        "duplicate_detection": {
            "plan_run_ids": duplicate_plan_ids,
            "record_run_ids": duplicate_record_ids,
        },
        "secret_scan": secrets,
        "runtime_storage": {
            "elapsed_wall_seconds": elapsed,
            "sum_cell_wall_seconds": sum(cell["wall_seconds"] for cell in cells),
            "runtime_by_model_agent": runtime_by_pair,
            "selected_run_artifact_bytes": artifact_bytes,
            "execution_started_at_utc": (
                execution_started_at.isoformat() if execution_started_at is not None else None
            ),
            "new_execution_cell_count": len(new_execution_cells),
            "new_execution_artifact_bytes": new_execution_artifact_bytes,
            "disk_free_bytes_at_audit": shutil.disk_usage(runs_root).free,
            "operator_observed_gpu_memory_samples_mib": gpu_samples_mib or {},
            "periodic_gpu_observations": gpu_observations or {},
        },
        "acceptance_checks": acceptance_checks,
        "cells": cells,
        "inputs": {"plan": str(plan_path), "plan_sha256": _sha256(plan_path)},
        "publication_eligible": False,
        "note": "This bounded tranche validates the pipeline and cannot support RQ1-RQ5 claims.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a balanced frozen study tranche")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-sample", action="append", default=[])
    parser.add_argument("--gpu-sample-file", type=Path)
    parser.add_argument(
        "--execution-metadata",
        type=Path,
        help="Optional JSON containing started_at_utc for run-artifact growth accounting",
    )
    args = parser.parse_args()
    execution_started_at = None
    if args.execution_metadata:
        execution_started_at = datetime.fromisoformat(
            str(_load(args.execution_metadata)["started_at_utc"])
        )
    payload = audit(
        args.plan,
        args.runs,
        _gpu_samples(args.gpu_sample),
        execution_started_at,
        _gpu_observations(args.gpu_sample_file),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], **payload["accounting"]}, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
