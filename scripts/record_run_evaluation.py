from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from tracecalib.instrumentation.schema import RunRecord, RunStatus


def _io_path(path: Path) -> Path:
    """Return a Windows extended path while preserving logical paths in metadata."""
    resolved = path.resolve()
    if sys.platform == "win32" and not str(resolved).startswith("\\\\?\\"):
        return Path(f"\\\\?\\{resolved}")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach a SWE-bench report to one run record")
    parser.add_argument("report", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--harness-cache", type=Path, required=True)
    args = parser.parse_args()

    report_bytes = _io_path(args.report).read_bytes()
    report = json.loads(report_bytes)
    run_record_path = args.run_dir / "run_record.json"
    raw_record = json.loads(_io_path(run_record_path).read_text(encoding="utf-8"))
    record = RunRecord.model_validate(raw_record)
    instance_id = record.task_id
    if report.get("submitted_ids") != [instance_id]:
        raise SystemExit("Harness report does not match the run-record instance")

    resolved = instance_id in report.get("resolved_ids", [])
    empty_patch = instance_id in report.get("empty_patch_ids", [])
    error = instance_id in report.get("error_ids", [])
    if error:
        status = RunStatus.INFRASTRUCTURE_FAILURE_RERUNNABLE
    elif resolved:
        status = RunStatus.COMPLETED_VALID_SUCCESS
    else:
        status = RunStatus.COMPLETED_VALID_AGENT_FAILURE

    evaluation_dir = args.run_dir / "evaluation"
    _io_path(evaluation_dir).mkdir(parents=True, exist_ok=True)
    compact_path = evaluation_dir / "summary.json"
    compact = {
        "schema_version": 1,
        "run_id": record.run_id,
        "instance_id": instance_id,
        "resolved": resolved,
        "empty_patch": empty_patch,
        "harness_error": error,
        "completed": instance_id in report.get("completed_ids", []),
        "harness_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "harness_revision": "2f621d545de944b174bf81894d9d11936b5bb8ae",
        "harness_network_mode": "offline_local_image_git_objects",
        "harness_raw_cache_sha256": hashlib.sha256(
            _io_path(args.harness_cache).read_bytes()
        ).hexdigest(),
    }
    _io_path(compact_path).write_text(
        json.dumps(compact, indent=2) + "\n", encoding="utf-8"
    )
    raw_record.update(
        {
            "status": status,
            "resolved": resolved,
            "infrastructure_reason": "SWE-bench harness error" if error else None,
            "evaluation_path": str(compact_path),
        }
    )
    RunRecord.model_validate(raw_record)
    _io_path(run_record_path).write_text(
        json.dumps(raw_record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(compact | {"status": status}, indent=2))
    if error:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
