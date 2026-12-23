import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.connect_rq2_human_targets import connect


def _write_inputs(tmp_path: Path, outcome_partition: str = "train") -> tuple[Path, ...]:
    records = []
    targets = []
    feature_rows = []
    outcomes = []
    for index in range(127):
        packet = f"RQ2-PKT-{index + 1:04d}"
        run = f"run-{index + 1}"
        records.append({
            "packet_id": packet, "run_id": run, "task_id": f"task-{index}",
            "repository": "org/repo", "partition": outcome_partition,
        })
        targets.append({
            "packet_id": packet, "final_stage": "retrieval",
            "resolution_source": "exact_pre_adjudication_agreement",
            "pre_adjudication_agreement": True,
        })
        outcomes.append({"run_id": run, "resolved": index == 0, "status": "ok", "partition": outcome_partition})
        for stage in ("retrieval", "planning"):
            feature_rows.append({
                "run_id": run, "partition": outcome_partition, "condition": "clean",
                "agent_id": "agent", "seed": 1, "model_id": "model",
                "task_id": f"task-{index}", "model_revision": "rev",
                "repository": "org/repo", "checkpoint": 1.0, "event_count": 2.0,
                "stage": stage, "stage_fraction": 0.5,
            })
    manifest = tmp_path / "sampling.json"
    manifest.write_text(json.dumps({"records": records}), encoding="utf-8")
    final = tmp_path / "targets.jsonl"
    final.write_text("".join(json.dumps(row) + "\n" for row in targets), encoding="utf-8")
    features = tmp_path / "features.parquet"
    pd.DataFrame(feature_rows).to_parquet(features, index=False)
    outcome_path = tmp_path / "outcomes.parquet"
    pd.DataFrame(outcomes).to_parquet(outcome_path, index=False)
    return manifest, final, features, outcome_path


def test_connects_only_unresolved_train_cal_targets(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)
    audit = connect(*paths, tmp_path / "out")
    assert audit["annotation_census"] == 127
    assert audit["resolved_excluded"] == 1
    assert audit["unresolved_target_count"] == 126
    assert audit["test_outcomes_read"] is False
    assert audit["test_rows_emitted"] == 0


def test_rejects_test_outcomes(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path, outcome_partition="test")
    with pytest.raises(ValueError, match="forbidden partition"):
        connect(*paths, tmp_path / "out")
