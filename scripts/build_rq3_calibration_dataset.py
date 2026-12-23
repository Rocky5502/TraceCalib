"""Build an outcome-free RQ3 calibration feature/resource dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

RESOURCE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "tests_run",
    "wall_seconds",
    "estimated_cost_usd",
    "local_gpu_seconds",
    "local_cpu_seconds",
)
FORBIDDEN = {"resolved", "status", "gold_patch", "hidden_tests", "true_failure_stage"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(features: pd.DataFrame, runs_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    if FORBIDDEN.intersection(features.columns):
        raise ValueError("feature input contains outcome/sealed fields")
    rows = features[features["checkpoint"].eq(1.0)].copy()
    rows = rows[rows["partition"].isin(["train", "calibration"])].copy()
    if rows.empty or rows["run_id"].duplicated().any():
        raise ValueError("expected one terminal checkpoint per eligible run")
    resources: list[dict[str, Any]] = []
    for run_id in rows["run_id"].astype(str):
        record_path = runs_root / run_id / "run_record.json"
        record = json.loads(record_path.read_text(encoding="utf-8-sig"))
        resource = {"run_id": run_id}
        for field in RESOURCE_FIELDS:
            resource[f"resource_{field}"] = record.get(field)
        resources.append(resource)
    merged = rows.merge(pd.DataFrame(resources), on="run_id", how="left", validate="one_to_one")
    for field in RESOURCE_FIELDS:
        observed = pd.to_numeric(merged[f"resource_{field}"], errors="coerce").dropna()
        if (observed < 0).any():
            raise ValueError(f"resource field {field} contains negative values")
    missing = {
        field: int(merged[f"resource_{field}"].isna().sum())
        for field in RESOURCE_FIELDS
        if f"resource_{field}" in merged
    }
    manifest = {
        "schema_version": 1,
        "status": "FEATURES_READY_RESOURCE_ACCOUNTING_INCOMPLETE"
        if missing.get("local_gpu_seconds") or missing.get("local_cpu_seconds")
        else "READY_FOR_MODEL_FIT",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "sealed_test_rows": 0,
        "outcome_columns": [],
        "rows": len(merged),
        "partition_counts": merged["partition"].value_counts().sort_index().to_dict(),
        "resource_missing_counts": missing,
    }
    return merged, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    args = parser.parse_args()
    frame, manifest = build(pd.read_parquet(args.features), args.runs_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    manifest["inputs"] = {args.features.as_posix(): _sha256(args.features)}
    manifest["output_sha256"] = _sha256(args.out)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "rows": manifest["rows"]}))


if __name__ == "__main__":
    main()
