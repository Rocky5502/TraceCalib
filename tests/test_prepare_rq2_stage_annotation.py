from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.prepare_rq2_stage_annotation import FORBIDDEN_VISIBLE_KEYS, prepare


def _run(root: Path, run_id: str, problem: str) -> None:
    directory = root / run_id
    directory.mkdir(parents=True)
    (directory / "normalized_trace.jsonl").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "step_id": 0,
                "progress": 0.5,
                "stage": "repair",
                "event_type": "tool",
                "model_id": "hidden-model",
                "agent_id": "hidden-agent",
                "uncertainty": {"score": 0.9},
                "action": "pytest -q",
                "retrieval_refs": ["src/example.py"],
                "tool_error": "one visible command error",
                "diff_ref": "private.patch",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (directory / "native_trajectory.json").write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"<pr_description>{problem}</pr_description>",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_prepare_is_outcome_independent_and_blinded(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    ids = ["run-train", "run-cal", "run-test"]
    for run_id in ids:
        _run(runs, run_id, f"Neutral task for {run_id}")
    features = pd.DataFrame(
        [
            {
                "run_id": run_id,
                "task_id": f"task-{index}",
                "repository": "org/repo",
                "partition": partition,
                "model_id": "must-not-appear",
                "agent_id": "must-not-appear",
                "condition": "must-not-appear",
                "checkpoint": 1.0,
            }
            for index, (run_id, partition) in enumerate(
                zip(ids, ("train", "calibration", "test"), strict=True)
            )
        ]
    )
    feature_path = tmp_path / "features.parquet"
    features.to_parquet(feature_path, index=False)
    manifest_path = tmp_path / "accepted.json"
    manifest_path.write_text(json.dumps({"run_ids": ids}), encoding="utf-8")

    tasks_path = tmp_path / "tasks.parquet"
    pd.DataFrame(
        {
            "instance_id": ["task-0", "task-1", "task-2"],
            "problem_statement": ["Frozen zero", "Frozen one", "Frozen two"],
        }
    ).to_parquet(tasks_path, index=False)

    manifest, audit, payload, first_ten = prepare(
        feature_path, manifest_path, runs, tasks_path
    )

    assert manifest["packet_count"] == 2
    assert manifest["outcome_artifacts_read"] is False
    assert audit["partition_counts"] == {"calibration": 1, "train": 1}
    assert audit["status"] == "PASS"
    assert len(first_ten["cases"]) == 2
    assert all(case["important_evidence_event_ids"] for case in first_ten["cases"])
    assert {case["neutral_case_summary"] for case in payload["cases"]} == {
        "Frozen zero",
        "Frozen one",
    }
    assert all(case["primary_stage"] == "" for case in payload["cases"])
    assert payload["first_ten_card_audit"]
    assert all(
        row["reviewability"] == "INSUFFICIENT_EVIDENCE_FOR_HUMAN_STAGE_LABEL"
        for row in payload["first_ten_card_audit"]
    )
    assert payload["evidence_cards"]
    visible_keys = set().union(*(event.keys() for event in payload["evidence"]))
    assert not visible_keys.intersection(FORBIDDEN_VISIBLE_KEYS)
    serialized = json.dumps(payload)
    assert "must-not-appear" not in serialized
    assert "run-test" not in serialized
    assert "private.patch" not in serialized
