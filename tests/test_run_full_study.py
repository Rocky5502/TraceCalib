from __future__ import annotations

from pathlib import Path

import pytest

from scripts.run_full_study import (
    _archive_harness_error_summary,
    _archive_harness_report,
    _is_file,
    _rerunnable_harness_failure,
    _state,
    _write_json,
    bounded_validation_batch,
    repository_is_clean,
    resolve_model_source,
    validate_execution,
    validate_selected_technical_feasibility,
)
from scripts.run_scientific_pilot import _harness_failure_marker
from tracecalib.pilot.matrix import PilotCell


def _plan(status: str = "READY") -> dict:
    return {
        "status": status,
        "requested_cells": 1440,
        "protocol_blockers": [],
        "cells": [{"run_id": f"run-{index}"} for index in range(1440)],
    }


def test_long_path_file_check_matches_long_path_writer(tmp_path: Path) -> None:
    target = tmp_path / ("long-" + "x" * 220) / "artifact.json"

    _write_json(target, {"status": "ok"})

    assert _is_file(target)


def test_execution_requires_ready_plan_and_frozen_protocol() -> None:
    validate_execution(_plan(), {"status": "FROZEN", "candidate_blockers": []})

    with pytest.raises(ValueError, match="not READY"):
        validate_execution(_plan("BLOCKED_PROTOCOL_NOT_FROZEN"), {"status": "FROZEN"})
    with pytest.raises(ValueError, match="not cleanly FROZEN"):
        validate_execution(_plan(), {"status": "CANDIDATE_NOT_FROZEN"})
    with pytest.raises(ValueError, match="scope does not authorize"):
        validate_execution(
            _plan(), {"status": "FROZEN", "candidate_blockers": [], "scope": "rq4"}
        )


def test_selected_context_infeasible_cell_is_refused() -> None:
    cell = PilotCell(
        run_id="run-blocked",
        instance_id="repo__issue-1",
        agent_id="agentless",
        model_key="qwen3_8b",
        condition="retrieval_degradation",
        seed=20260825,
    )
    plan = {
        "cells": [
            {
                "run_id": cell.run_id,
                "technical_feasibility": "infeasible_pending_deterministic_replacement",
            }
        ]
    }
    with pytest.raises(ValueError, match="context-infeasible"):
        validate_selected_technical_feasibility([cell], plan)


def test_bounded_validation_batch_covers_all_six_local_pairs(tmp_path: Path) -> None:
    cells = [
        PilotCell(
            run_id=f"{model}-{agent}",
            instance_id="repo__issue-1",
            agent_id=agent,
            model_key=model,
            condition="clean",
            seed=20260825,
        )
        for model in ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
        for agent in ("mini_swe_agent", "agentless")
    ]

    (tmp_path / "repo__issue-1.json").write_text("{}", encoding="utf-8")
    selected = bounded_validation_batch(cells, tmp_path)

    assert len(selected) == 6
    assert {(cell.model_key, cell.agent_id) for cell in selected} == {
        (model, agent)
        for model in ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
        for agent in ("mini_swe_agent", "agentless")
    }


def test_bounded_validation_batch_skips_task_without_agentless_structure(
    tmp_path: Path,
) -> None:
    cells = [
        PilotCell(
            run_id=f"{instance}-{model}-{agent}",
            instance_id=instance,
            agent_id=agent,
            model_key=model,
            condition="clean",
            seed=20260825,
        )
        for instance in ("repo__missing-1", "repo__ready-2")
        for model in ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
        for agent in ("mini_swe_agent", "agentless")
    ]
    (tmp_path / "repo__ready-2.json").write_text("{}", encoding="utf-8")

    selected = bounded_validation_batch(cells, tmp_path)

    assert {cell.instance_id for cell in selected} == {"repo__ready-2"}


def test_bounded_validation_batch_requires_agentless_ready_common_task(
    tmp_path: Path,
) -> None:
    cells = [
        PilotCell(
            run_id=f"{model}-{agent}",
            instance_id="repo__issue-1",
            agent_id=agent,
            model_key=model,
            condition="clean",
            seed=20260825,
        )
        for model in ("qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it")
        for agent in ("mini_swe_agent", "agentless")
    ]

    with pytest.raises(ValueError, match="No Agentless-ready"):
        bounded_validation_batch(cells, tmp_path)


def test_gemma_uses_verified_local_directory(tmp_path: Path) -> None:
    model_dir = tmp_path / "gemma"
    model_dir.mkdir()
    spec = {"model_id": "google/gemma", "revision": "revision"}
    access = {
        "models": {
            "google/gemma": {
                "cached": True,
                "revision_match": True,
                "local_dir": str(model_dir),
                "verification": {"passed": True},
            }
        }
    }

    source = resolve_model_source(
        "gemma_3_12b_it", spec, {}, access, lambda path: f"wsl:{path.name}"
    )

    assert source == "wsl:gemma"


def test_cached_model_requires_exact_revision() -> None:
    spec = {"model_id": "owner/model", "revision": "expected"}
    cache = {
        "owner/model": {
            "revisions": ["other"],
            "snapshot_paths": ["/cache/snapshots/other"],
        }
    }

    with pytest.raises(ValueError, match="Exact cached revision"):
        resolve_model_source("qwen3_8b", spec, cache, {}, lambda path: str(path))


def test_repository_clean_check(tmp_path: Path) -> None:
    assert not repository_is_clean(tmp_path)


def test_json_writer_supports_long_windows_paths(tmp_path: Path) -> None:
    padding = max(1, 222 - len(str(tmp_path.resolve())) - 1)
    long_directory = tmp_path / ("x" * padding)
    target = _harness_failure_marker(long_directory)

    _write_json(target, {"status": "infrastructure_failure"})

    assert target.is_file()
    assert "infrastructure_failure" in target.read_text(encoding="utf-8")


def test_harness_error_summary_is_awaiting_rerun_and_preserved(tmp_path: Path) -> None:
    cell = PilotCell(
        run_id="run-1",
        instance_id="repo__issue-1",
        agent_id="agentless",
        model_key="qwen3_8b",
        condition="clean",
        seed=20260825,
    )
    run_dir = tmp_path / cell.run_id
    evaluation = run_dir / "evaluation"
    evaluation.mkdir(parents=True)
    (run_dir / "prediction.json").write_text("{}", encoding="utf-8")
    (run_dir / "run_record.json").write_text("{}", encoding="utf-8")
    (evaluation / "summary.json").write_text(
        '{"harness_error": true}', encoding="utf-8"
    )

    assert _state(cell, tmp_path) == "awaiting_evaluation"
    archived = _archive_harness_error_summary(run_dir)

    assert archived is not None and archived.is_file()
    assert not (evaluation / "summary.json").exists()


def test_harness_retry_requires_valid_uncertainty_trace(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    evaluation = run_dir / "evaluation"
    evaluation.mkdir(parents=True)
    (run_dir / "prediction.json").write_text("{}", encoding="utf-8")
    (evaluation / "summary.json").write_text(
        '{"harness_error": true}', encoding="utf-8"
    )
    record = {
        "status": "infrastructure_failure_rerunnable",
        "confidence_probe_count": 4,
        "uncertainty_attachment": {"missing_response_events": 0},
        "uncertainty_coverage": {
            "missing_token_metric_events": 0,
            "incomplete_checkpoint_probe_events": 0,
        },
        "uncertainty_instrumentation_usage": {"requests": 10},
    }

    assert _rerunnable_harness_failure(record, run_dir)
    record["confidence_probe_count"] = 0
    assert not _rerunnable_harness_failure(record, run_dir)


def test_harness_report_is_preserved_before_retry(tmp_path: Path) -> None:
    cell = PilotCell(
        run_id="run-1",
        instance_id="repo__issue-1",
        agent_id="agentless",
        model_key="qwen3_8b",
        condition="clean",
        seed=20260825,
    )
    report_root = tmp_path / "artifacts" / "harness_reports"
    report_root.mkdir(parents=True)
    report = report_root / "owner__model.run-1.json"
    report.write_text('{"error_ids": ["repo__issue-1"]}', encoding="utf-8")

    archived = _archive_harness_report(tmp_path, "owner/model", cell)

    assert archived is not None and archived.is_file()
    assert not report.exists()
