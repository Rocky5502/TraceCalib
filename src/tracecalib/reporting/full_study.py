from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tracecalib.reporting.contracts import TableContract

VALID_STATUSES = {"completed_valid_success", "completed_valid_agent_failure"}
FINAL_EXCLUSIONS = {"infrastructure_failure_excluded", "protocol_exclusion"}


def _io_path(path: Path) -> Path:
    resolved = path.resolve()
    if sys.platform == "win32" and not str(resolved).startswith("\\\\?\\"):
        return Path(f"\\\\?\\{resolved}")
    return resolved


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(_io_path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(_io_path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class StudyCellResult:
    run_id: str
    instance_id: str
    model_key: str
    model_id: str
    deployment: str
    agent_id: str
    condition: str
    seed: int
    state: str
    status: str
    valid: bool
    resolved: bool | None
    input_tokens: int
    output_tokens: int
    tool_calls: int
    tests_run: int
    wall_seconds: float
    estimated_cost_usd: float
    normalized_event_count: int | None
    record_sha256: str | None
    evaluation_sha256: str | None


def collect_cells(plan: dict[str, Any], run_root: Path) -> list[StudyCellResult]:
    results: list[StudyCellResult] = []
    for cell in plan.get("cells") or []:
        run_id = str(cell["run_id"])
        run_dir = run_root / run_id
        record_path = run_dir / "run_record.json"
        evaluation_path = run_dir / "evaluation" / "summary.json"
        record_exists = _io_path(record_path).is_file()
        evaluation_exists = _io_path(evaluation_path).is_file()
        record = _json(record_path) if record_exists else {}
        evaluation = _json(evaluation_path) if evaluation_exists else {}
        status = str(record.get("status") or "missing")
        valid = status in VALID_STATUSES and bool(evaluation)
        if valid:
            state = "valid_success" if bool(evaluation.get("resolved")) else "valid_failure"
        elif status in FINAL_EXCLUSIONS:
            state = status
        elif status == "infrastructure_failure_rerunnable":
            state = "infrastructure_failure_rerunnable"
        elif status == "provider_failure":
            state = "provider_failure"
        elif record_exists or _io_path(run_dir).exists():
            state = "partial"
        else:
            state = "missing"
        results.append(
            StudyCellResult(
                run_id=run_id,
                instance_id=str(cell["instance_id"]),
                model_key=str(cell["model_key"]),
                model_id=str(record.get("model_id") or ""),
                deployment=str(record.get("deployment") or ""),
                agent_id=str(cell["agent_id"]),
                condition=str(cell["condition"]),
                seed=int(cell["seed"]),
                state=state,
                status=status,
                valid=valid,
                resolved=bool(evaluation.get("resolved")) if valid else None,
                input_tokens=int(record.get("input_tokens", 0)),
                output_tokens=int(record.get("output_tokens", 0)),
                tool_calls=int(record.get("tool_calls", 0)),
                tests_run=int(record.get("tests_run", 0)),
                wall_seconds=float(record.get("wall_seconds", 0.0)),
                estimated_cost_usd=float(record.get("estimated_cost_usd", 0.0)),
                normalized_event_count=(
                    int(record["normalized_event_count"])
                    if record.get("normalized_event_count") is not None
                    else None
                ),
                record_sha256=sha256(record_path) if record_exists else None,
                evaluation_sha256=(sha256(evaluation_path) if evaluation_exists else None),
            )
        )
    return results


def run_accounting(rows: Iterable[StudyCellResult]) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(row) for row in rows])
    if frame.empty:
        raise ValueError("Full-study plan contains no cells")
    output: list[dict[str, Any]] = []
    groups = [("overall", frame), *list(frame.groupby("condition", sort=True))]
    for condition, group in groups:
        output.append(
            {
                "condition": condition,
                "requested": int(len(group)),
                "completed": int(
                    group["state"].isin({"valid_success", "valid_failure", *FINAL_EXCLUSIONS}).sum()
                ),
                "valid": int(group["valid"].sum()),
                "agent_failures": int(group["state"].eq("valid_failure").sum()),
                "infrastructure_failures": int(
                    group["state"].astype(str).str.startswith("infrastructure_failure").sum()
                ),
                "provider_failures": int(group["state"].eq("provider_failure").sum()),
                "exclusions": int(group["state"].isin(FINAL_EXCLUSIONS).sum()),
            }
        )
    return pd.DataFrame(output)


def resource_cost(rows: Iterable[StudyCellResult]) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(row) for row in rows])
    if frame.empty:
        raise ValueError("Full-study plan contains no cells")
    grouped = frame.groupby(["agent_id", "model_key", "condition"], sort=True, dropna=False)
    output = grouped.agg(
        valid_runs=("valid", "sum"),
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
        tool_calls=("tool_calls", "sum"),
        tests=("tests_run", "sum"),
        wall_hours=("wall_seconds", lambda values: float(values.sum()) / 3600),
        estimated_cost_usd=("estimated_cost_usd", "sum"),
    ).reset_index()
    output["gpu_hours"] = output["wall_hours"]
    output["cpu_hours"] = pd.NA
    return output[
        [
            "agent_id",
            "model_key",
            "condition",
            "valid_runs",
            "input_tokens",
            "output_tokens",
            "tool_calls",
            "tests",
            "gpu_hours",
            "cpu_hours",
            "wall_hours",
            "estimated_cost_usd",
        ]
    ]


def _median_iqr(values: pd.Series) -> str:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return "N/A"
    median = float(numeric.median())
    low = float(numeric.quantile(0.25))
    high = float(numeric.quantile(0.75))
    return f"{median:.1f} [{low:.1f}--{high:.1f}]"


def sample_characteristics(
    rows: Iterable[StudyCellResult],
    *,
    manually_labeled_failures: int | None,
    double_coded_traces: int | None,
    primary_stage_agreement: float | None,
) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(row) for row in rows])
    if frame.empty:
        raise ValueError("Full-study plan contains no cells")
    valid = frame.loc[frame["valid"]].copy()
    # Local OpenAI-compatible servers use deployment identifiers such as
    # ``wsl2_cuda_local_api``.  Prefix matching incorrectly classified those
    # runs as hosted API traffic, so identify locality from the full frozen
    # deployment identifier instead.
    local = valid["deployment"].astype(str).str.lower().str.contains("local", na=False)
    values: list[tuple[str, Any]] = [
        ("Unique SWE-bench tasks", valid["instance_id"].nunique()),
        (
            "Unique repositories",
            valid["instance_id"].astype(str).str.split("__", n=1).str[0].nunique(),
        ),
        ("Valid local trajectories", int(local.sum())),
        ("Valid API robustness trajectories", int((~local).sum())),
        ("Successful trajectories", int(valid["resolved"].eq(True).sum())),
        ("Failed trajectories", int(valid["resolved"].eq(False).sum())),
        ("Manually labeled failures", manually_labeled_failures),
        ("Double-coded traces", double_coded_traces),
        ("Primary-stage agreement", primary_stage_agreement),
        (
            "Median normalized events where recorded [IQR]",
            _median_iqr(valid["normalized_event_count"]),
        ),
        (
            "Median tokens per trajectory [IQR]",
            _median_iqr(valid["input_tokens"] + valid["output_tokens"]),
        ),
    ]
    return pd.DataFrame(
        {"statistic": [name for name, _ in values], "value": [value for _, value in values]}
    )


def final_publication_ready(
    plan: dict[str, Any], protocol: dict[str, Any], rows: Iterable[StudyCellResult]
) -> bool:
    cells = list(rows)
    terminal = {"valid_success", "valid_failure", *FINAL_EXCLUSIONS}
    return (
        plan.get("status") == "READY"
        and int(plan.get("requested_cells", 0)) == 1440
        and len(cells) == 1440
        and protocol.get("status") == "FROZEN"
        and not protocol.get("candidate_blockers")
        and all(cell.state in terminal for cell in cells)
    )


def _frame_sha256(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def write_table(
    frame: pd.DataFrame,
    stem: Path,
    *,
    contract: TableContract,
    provenance: dict[str, Any],
) -> None:
    required_columns = [*contract.primary_key, *contract.metrics]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{contract.name} missing frozen columns: {missing}")
    if frame.duplicated(list(contract.primary_key)).any():
        raise ValueError(f"{contract.name} contains duplicate primary keys")
    if contract.output_stem and stem.name != contract.output_stem:
        raise ValueError(f"{contract.name} must use output stem {contract.output_stem}")
    required_provenance = {
        "analysis_commit",
        "run_manifest_sha256",
        "dataset_revision",
        "model_revision",
        "agent_revision",
        "protocol_freeze_id",
        "generated_at_utc",
    }
    missing_provenance = sorted(required_provenance - provenance.keys())
    if missing_provenance:
        raise ValueError(f"{contract.name} missing provenance: {missing_provenance}")
    empty_provenance = sorted(
        key for key in required_provenance if provenance.get(key) in (None, "", {}, [])
    )
    if empty_provenance:
        raise ValueError(f"{contract.name} has empty provenance: {empty_provenance}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    selected = frame.loc[:, required_columns].copy()
    selected.to_csv(stem.with_suffix(".long.csv"), index=False, lineterminator="\n")
    formatted = selected.copy()
    numeric = formatted.select_dtypes(include="number").columns
    formatted[numeric] = formatted[numeric].round(4)
    formatted.to_csv(stem.with_suffix(".formatted.csv"), index=False)
    stem.with_suffix(".json").write_text(
        formatted.to_json(orient="records", indent=2) + "\n", encoding="utf-8"
    )
    stem.with_suffix(".tex").write_text(
        formatted.to_latex(index=False, na_rep="N/A", escape=True), encoding="utf-8"
    )
    artifact_provenance = {
        "schema_version": "tracecalib-final-table-v1",
        "table": contract.name,
        "manuscript_slot": contract.manuscript_slot,
        "primary_key": list(contract.primary_key),
        "metrics": list(contract.metrics),
        "input_frame_sha256": _frame_sha256(selected),
        **provenance,
    }
    stem.with_suffix(".provenance.json").write_text(
        json.dumps(artifact_provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
