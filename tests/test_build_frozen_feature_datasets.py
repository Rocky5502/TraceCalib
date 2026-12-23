import json
from pathlib import Path

from scripts.build_frozen_feature_datasets import build
from tracecalib.instrumentation.schema import Stage, TraceEvent


def test_build_separates_online_features_from_outcomes(tmp_path: Path) -> None:
    run_id = "run-1"
    run_dir = tmp_path / "runs" / run_id
    (run_dir / "evaluation").mkdir(parents=True)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"tranche_selection": {"run_ids": [run_id]}}), encoding="utf-8")
    (run_dir / "run_record.json").write_text(
        json.dumps(
            {
                "status": "completed_valid_agent_failure",
                "task_id": "task-1",
                "model_id": "model",
                "model_revision": "revision",
                "agent_id": "agent",
                "condition": "clean",
                "seed": 1,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "evaluation" / "summary.json").write_text(
        json.dumps({"resolved": False}), encoding="utf-8"
    )
    event = TraceEvent(
        run_id=run_id,
        task_id="task-1",
        repository="org/repo",
        agent_id="agent",
        model_id="model",
        provider="local",
        seed=1,
        step_id=0,
        progress=1.0,
        stage=Stage.RETRIEVAL,
        event_type="response",
        model_response_ref="sha256:content",
        input_tokens=10,
        output_tokens=2,
        uncertainty={"mean_token_entropy": 0.1},
    )
    (run_dir / "normalized_trace.jsonl").write_text(
        event.model_dump_json() + "\n", encoding="utf-8"
    )

    rq1, rq2, outcomes, audit = build(plan, tmp_path / "runs")

    assert len(rq1) == 4
    assert len(rq2) == 4 * len(Stage)
    assert len(outcomes) == 1
    assert "resolved" not in rq1.columns
    assert not bool(outcomes.iloc[0]["resolved"])
    assert audit["status"] == "PASS"
    contract = audit["feature_contract"]
    assert "uncertainty_mean_mean_token_entropy" in contract["white_box_local_only_fields"]
    assert "uncertainty_mean_mean_token_entropy" not in contract["black_box_common_fields"]
    assert audit["dry_run_checks"]["rq2_stage_mapping_validated"] is True
    assert audit["publication_eligible"] is False


def test_build_accepts_frozen_amendment_tranche_front(tmp_path: Path) -> None:
    run_ids = [f"run-{index}" for index in range(18)]
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "tranche_id": "swebench-core-v1.5-amendment-01-tranche-02",
                "cells": [{"run_id": run_id} for run_id in run_ids],
            }
        ),
        encoding="utf-8",
    )

    try:
        build(plan, tmp_path / "runs")
    except ValueError as exc:
        assert str(exc) == "No valid frozen runs were available for feature construction"
    else:
        raise AssertionError("empty run store unexpectedly produced feature data")
