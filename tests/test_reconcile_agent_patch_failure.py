from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.reconcile_agent_patch_failure import (
    FAILURE_CLASS,
    detect_agent_patch_apply_failure,
    reconcile,
)


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    run_dir = tmp_path / "run-1"
    evaluation = run_dir / "evaluation"
    evaluation.mkdir(parents=True)
    record = {
        "run_id": "run-1",
        "task_id": "owner__repo-1",
        "repository": "owner/repo",
        "repository_commit": "abc",
        "benchmark_version": "benchmark@rev",
        "dataset_revision": "rev",
        "agent_id": "agent",
        "agent_revision": "agent-rev",
        "model_id": "model",
        "provider": "local",
        "deployment": "test",
        "condition": "clean",
        "seed": 1,
        "requested_at_utc": "2026-01-01T00:00:00Z",
        "completed_at_utc": "2026-01-01T00:01:00Z",
        "status": "infrastructure_failure_rerunnable",
        "resolved": False,
        "infrastructure_reason": "SWE-bench harness error",
    }
    (run_dir / "run_record.json").write_text(json.dumps(record), encoding="utf-8")
    prediction = [{"instance_id": "owner__repo-1", "model_patch": "--- a/a\n+++ b/a\n@@"}]
    (run_dir / "prediction.json").write_text(json.dumps(prediction), encoding="utf-8")
    (evaluation / "summary.json").write_text(
        json.dumps(
            {
                "harness_error": True,
                "completed": False,
                "harness_revision": "harness-rev",
                "harness_network_mode": "offline",
            }
        ),
        encoding="utf-8",
    )
    (evaluation / "harness.log").write_text(
        "owner__repo-1: >>>>> Patch Apply Failed:\npatch: unexpected end of file\n",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "submitted_ids": ["owner__repo-1"],
                "completed_ids": [],
                "empty_patch_ids": [],
                "error_ids": ["owner__repo-1"],
            }
        ),
        encoding="utf-8",
    )
    cache = tmp_path / "cache.jsonl"
    cache.write_text("{}\n", encoding="utf-8")
    return run_dir, report, cache


def test_detect_rejects_generic_harness_error() -> None:
    eligible, reason = detect_agent_patch_apply_failure(
        report={
            "submitted_ids": ["task"],
            "error_ids": ["task"],
            "completed_ids": [],
            "empty_patch_ids": [],
        },
        prediction=[{"instance_id": "task", "model_patch": "--- a/a\n+++ b/a"}],
        harness_log="Docker daemon unavailable",
        instance_id="task",
    )
    assert not eligible
    assert "does not explicitly report" in reason


def test_reconcile_preserves_raw_evidence_and_marks_valid_failure(tmp_path: Path) -> None:
    run_dir, report, cache = _write_fixture(tmp_path)
    when = datetime(2026, 9, 6, 12, 0, tzinfo=UTC)

    result = reconcile(
        run_dir=run_dir,
        report_path=report,
        harness_cache=cache,
        now=when,
    )

    assert result["failure_class"] == FAILURE_CLASS
    assert result["harness_error"] is False
    assert result["raw_harness_error"] is True
    assert result["fresh_model_inference_performed"] is False
    updated = json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
    assert updated["status"] == "completed_valid_agent_failure"
    assert updated["infrastructure_reason"] is None
    attempts = list((run_dir / "evaluation/reconciliation_attempts").iterdir())
    assert len(attempts) == 1
    assert (attempts[0] / "run_record.before.json").is_file()
    assert (attempts[0] / "summary.before.json").is_file()
    assert (attempts[0] / "reconciliation_manifest.json").is_file()


def test_reconcile_refuses_to_repeat(tmp_path: Path) -> None:
    run_dir, report, cache = _write_fixture(tmp_path)
    reconcile(run_dir=run_dir, report_path=report, harness_cache=cache)
    with pytest.raises(ValueError, match="Unexpected pre-reconciliation status"):
        reconcile(run_dir=run_dir, report_path=report, harness_cache=cache)
