from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.prepare_progressive_analysis_inputs import BASELINE_FIELDS, prepare
from tracecalib.analysis.contracts import PIPELINE_VALIDATION_STATUS
from tracecalib.instrumentation.schema import Stage


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs(tmp_path: Path) -> tuple[list[Path], Path, Path]:
    directory = tmp_path / "tranche"
    directory.mkdir()
    models = {
        "qwen": ("org/qwen", "qrev"),
        "mistral": ("org/mistral", "mrev"),
        "gemma": ("org/gemma", "grev"),
    }
    partitions = ("train", "calibration", "test")
    feature_rows = []
    stage_rows = []
    outcome_rows = []
    task_rows = []
    for family, (model_id, revision) in models.items():
        for partition in partitions:
            run_id = f"{family}-{partition}"
            task_id = f"repo__{family}-{partition}"
            common = {
                "run_id": run_id,
                "task_id": task_id,
                "model_id": model_id,
                "model_revision": revision,
                "agent_id": "agentless",
                "condition": "clean",
                "seed": 1,
            }
            task_rows.append(
                {
                    "instance_id": task_id,
                    "repo": f"org/{partition}",
                    "partition": partition,
                }
            )
            for checkpoint in (0.25, 0.5, 0.75, 1.0):
                feature = common | {
                    "checkpoint": checkpoint,
                    "event_count": 2,
                    "observed_progress": checkpoint,
                    "input_tokens": 10,
                    "output_tokens": 3,
                    "stage_transition_rate": 0.5,
                    "uncertainty_mean_verbal_confidence": 0.7,
                    "uncertainty_mean_mean_token_logprob": -0.2,
                    "uncertainty_mean_mean_token_entropy": 0.3,
                    "uncertainty_mean_self_consistency": 0.8,
                    "uncertainty_mean_sample_disagreement": 0.2,
                }
                feature_rows.append(feature)
                for stage in Stage:
                    stage_rows.append(
                        common
                        | {
                            "checkpoint": checkpoint,
                            "event_count": 2,
                            "stage": stage.value,
                            "stage_fraction": 1.0 if stage is Stage.GENERATION else 0.0,
                        }
                    )
            outcome_rows.append(common | {"status": "completed_valid_success", "resolved": True})

    paths = {
        "rq1": directory / "rq1_checkpoint_features.parquet",
        "rq2": directory / "rq2_checkpoint_stage_features.parquet",
        "outcomes": directory / "offline_outcomes.parquet",
    }
    pd.DataFrame(feature_rows).to_parquet(paths["rq1"], index=False)
    pd.DataFrame(stage_rows).to_parquet(paths["rq2"], index=False)
    pd.DataFrame(outcome_rows).to_parquet(paths["outcomes"], index=False)
    audit = {
        "status": "PASS",
        "publication_eligible": False,
        "valid_run_count": len(outcome_rows),
        "outputs": {
            name: {"sha256": _sha256(path)} for name, path in paths.items()
        },
    }
    (directory / "feature_dataset_audit.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": task_rows}), encoding="utf-8")
    model_path = tmp_path / "models.yaml"
    model_path.write_text(
        "local_models:\n"
        + "".join(
            f"  {family}:\n    model_id: {model_id}\n    revision: {revision}\n"
            for family, (model_id, revision) in models.items()
        ),
        encoding="utf-8",
    )
    return [directory], tasks, model_path


def test_prepares_coverage_rq2_and_unsealed_lomo_contracts(tmp_path: Path) -> None:
    rq1, rq2, outcomes, audit, rq2_contract, rq5 = prepare(*_inputs(tmp_path))

    assert rq1["run_id"].nunique() == 9
    assert rq2["run_id"].nunique() == 9
    assert outcomes["run_id"].nunique() == 6
    assert "test" not in set(outcomes["partition"])
    assert audit["status"] == PIPELINE_VALIDATION_STATUS
    assert audit["accepted_run_count"] == 9
    assert audit["unsealed_outcome_run_count"] == 6
    assert audit["all_model_agent_baselines_complete"] is True
    assert all(
        row[name]["complete"]
        for row in audit["model_agent_coverage"]
        for name in BASELINE_FIELDS
    )
    assert rq2_contract["locked_target_available"] is False
    assert rq2_contract["execution_ready"] is False
    assert rq2_contract["transfer_folds"][0]["fit_repositories"] == ["org/train"]
    assert rq2_contract["transfer_folds"][0]["calibration_repositories"] == [
        "org/calibration"
    ]
    assert rq2_contract["transfer_folds"][0]["held_out_repository"] == "org/test"
    assert len(rq2_contract["ablation_comparisons"]) == 3
    assert rq5["sealed_test_outcomes_loaded"] is False
    assert rq5["fit_ready"] is True
    assert rq5["calibration_ready"] is True
    assert all(not fold["sealed_test_run_ids"] for fold in rq5["folds"])
    assert all(fold["target_family_absent_from_fit"] for fold in rq5["folds"])
    rq5_features = rq5["_rq5_features"]
    assert not set(rq5["white_box_fields_excluded"]).intersection(rq5_features.columns)
    assert "resolved" not in rq5_features.columns
