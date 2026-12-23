"""Reclassify a harness-rejected malformed model patch as a valid agent failure.

This is a post-execution, no-inference reconciliation.  It is deliberately
conservative: the SWE-bench report must identify exactly one submitted error,
the stored model patch must be non-empty, and the harness log must explicitly
say that patch application failed.  Raw artifacts are copied to an immutable
timestamped evidence directory before normalized accounting is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.instrumentation.schema import RunRecord, RunStatus

FAILURE_CLASS = "agent_submission_patch_apply_failure"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_agent_patch_apply_failure(
    *,
    report: dict[str, Any],
    prediction: Any,
    harness_log: str,
    instance_id: str,
) -> tuple[bool, str]:
    """Return a conservative classification and an evidence explanation."""
    if report.get("submitted_ids") != [instance_id]:
        return False, "report does not contain exactly the run-record instance"
    if report.get("error_ids") != [instance_id]:
        return False, "instance is not the report's sole harness error"
    if instance_id in report.get("completed_ids", []):
        return False, "harness already reports the instance completed"
    if instance_id in report.get("empty_patch_ids", []):
        return False, "harness reports an empty patch rather than a malformed patch"
    if not isinstance(prediction, list) or len(prediction) != 1:
        return False, "prediction is not a one-instance submission list"
    row = prediction[0]
    if not isinstance(row, dict) or row.get("instance_id") != instance_id:
        return False, "prediction instance does not match the run record"
    patch = row.get("model_patch")
    if not isinstance(patch, str) or not patch.strip():
        return False, "stored model patch is empty"
    lowered = harness_log.lower()
    if "patch apply failed" not in lowered:
        return False, "harness log does not explicitly report patch-application failure"
    return (
        True,
        "A non-empty model-generated patch was submitted, and the SWE-bench harness "
        "rejected that patch during application before tests; this is an agent "
        "submission failure, not an infrastructure outage.",
    )


def reconcile(
    *,
    run_dir: Path,
    report_path: Path,
    harness_cache: Path,
    now: datetime | None = None,
) -> dict[str, Any]:
    record_path = run_dir / "run_record.json"
    prediction_path = run_dir / "prediction.json"
    evaluation_dir = run_dir / "evaluation"
    summary_path = evaluation_dir / "summary.json"
    log_path = evaluation_dir / "harness.log"
    required = [record_path, prediction_path, summary_path, log_path, report_path, harness_cache]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required reconciliation evidence is missing: {missing}")

    raw_record = _load(record_path)
    record = RunRecord.model_validate(raw_record)
    report = _load(report_path)
    prediction = _load(prediction_path)
    old_summary = _load(summary_path)
    eligible, explanation = detect_agent_patch_apply_failure(
        report=report,
        prediction=prediction,
        harness_log=log_path.read_text(encoding="utf-8", errors="replace"),
        instance_id=record.task_id,
    )
    if not eligible:
        raise ValueError(f"Refusing reconciliation: {explanation}")
    if record.status != RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE:
        raise ValueError(f"Unexpected pre-reconciliation status: {record.status}")
    if old_summary.get("harness_error") is not True:
        raise ValueError("Stored summary is not an unreconciled harness error")

    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    evidence_dir = evaluation_dir / "reconciliation_attempts" / stamp
    if evidence_dir.exists():
        raise FileExistsError(f"Reconciliation evidence directory already exists: {evidence_dir}")
    evidence_dir.mkdir(parents=True)
    evidence_sources = {
        "run_record.before.json": record_path,
        "summary.before.json": summary_path,
        "prediction.json": prediction_path,
        "harness.log": log_path,
        "harness_report.json": report_path,
    }
    for name, source in evidence_sources.items():
        shutil.copy2(source, evidence_dir / name)

    reconciled_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat()
    compact = {
        "schema_version": 2,
        "run_id": record.run_id,
        "instance_id": record.task_id,
        "resolved": False,
        "empty_patch": False,
        "harness_error": False,
        "completed": True,
        "raw_harness_error": True,
        "raw_harness_completed": bool(old_summary.get("completed")),
        "agent_submission_error": True,
        "failure_class": FAILURE_CLASS,
        "failure_reason": explanation,
        "reconciled_at_utc": reconciled_at,
        "fresh_model_inference_performed": False,
        "harness_rerun_performed": False,
        "harness_report_sha256": _sha256(report_path),
        "harness_revision": old_summary.get("harness_revision"),
        "harness_network_mode": old_summary.get("harness_network_mode"),
        "harness_raw_cache_sha256": _sha256(harness_cache),
        "raw_evidence_dir": evidence_dir.as_posix(),
    }
    raw_record.update(
        {
            "status": RunStatus.COMPLETED_VALID_AGENT_FAILURE,
            "resolved": False,
            "infrastructure_reason": None,
            "evaluation_path": str(summary_path),
            "evaluation_reconciliation": {
                "failure_class": FAILURE_CLASS,
                "reconciled_at_utc": reconciled_at,
                "fresh_model_inference_performed": False,
                "harness_rerun_performed": False,
                "raw_evidence_dir": evidence_dir.as_posix(),
            },
        }
    )
    RunRecord.model_validate(raw_record)

    summary_tmp = summary_path.with_suffix(".json.tmp")
    record_tmp = record_path.with_suffix(".json.tmp")
    summary_tmp.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    record_tmp.write_text(json.dumps(raw_record, indent=2) + "\n", encoding="utf-8")
    summary_tmp.replace(summary_path)
    record_tmp.replace(record_path)

    manifest = {
        "schema_version": 1,
        "reconciled_at_utc": reconciled_at,
        "run_id": record.run_id,
        "instance_id": record.task_id,
        "classification": FAILURE_CLASS,
        "explanation": explanation,
        "fresh_model_inference_performed": False,
        "harness_rerun_performed": False,
        "before_sha256": {
            name: _sha256(evidence_dir / name) for name in evidence_sources
        },
        "after_sha256": {
            "run_record.json": _sha256(record_path),
            "summary.json": _sha256(summary_path),
        },
    }
    (evidence_dir / "reconciliation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return compact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--harness-cache", type=Path, required=True)
    args = parser.parse_args()
    result = reconcile(
        run_dir=args.run_dir,
        report_path=args.report,
        harness_cache=args.harness_cache,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
