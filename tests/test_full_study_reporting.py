from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tracecalib.reporting.contracts import load_contracts
from tracecalib.reporting.full_study import (
    _io_path,
    collect_cells,
    final_publication_ready,
    resource_cost,
    run_accounting,
    sample_characteristics,
    write_table,
)


def _plan() -> dict:
    return {
        "status": "READY",
        "requested_cells": 2,
        "cells": [
            {
                "run_id": "run-1",
                "instance_id": "owner__repo-1",
                "model_key": "model",
                "agent_id": "agent",
                "condition": "clean",
                "seed": 1,
            },
            {
                "run_id": "run-2",
                "instance_id": "owner__repo-2",
                "model_key": "model",
                "agent_id": "agent",
                "condition": "clean",
                "seed": 1,
            },
        ],
    }


def _write_run(root: Path, run_id: str, *, resolved: bool) -> None:
    run_dir = root / run_id
    (run_dir / "evaluation").mkdir(parents=True)
    status = "completed_valid_success" if resolved else "completed_valid_agent_failure"
    (run_dir / "run_record.json").write_text(
        json.dumps(
            {
                "status": status,
                "model_id": "owner/model",
                "input_tokens": 10,
                "output_tokens": 2,
                "tool_calls": 3,
                "tests_run": 1,
                "wall_seconds": 36,
                "estimated_cost_usd": 0,
                "deployment": "local_nf4",
                "normalized_event_count": 8 if resolved else 12,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "evaluation" / "summary.json").write_text(
        json.dumps({"resolved": resolved}), encoding="utf-8"
    )


def _set_run_field(root: Path, run_id: str, key: str, value: object) -> None:
    path = root / run_id / "run_record.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if value is None:
        record.pop(key, None)
    else:
        record[key] = value
    path.write_text(json.dumps(record), encoding="utf-8")


def test_accounting_and_costs_come_from_run_artifacts(tmp_path: Path) -> None:
    _write_run(tmp_path, "run-1", resolved=True)
    _write_run(tmp_path, "run-2", resolved=False)

    cells = collect_cells(_plan(), tmp_path)
    accounting = run_accounting(cells).set_index("condition")
    costs = resource_cost(cells)

    assert accounting.loc["overall", "valid"] == 2
    assert accounting.loc["overall", "agent_failures"] == 1
    assert costs.loc[0, "input_tokens"] == 20
    assert costs.loc[0, "wall_hours"] == 0.02


def test_collect_cells_reads_long_windows_run_paths(tmp_path: Path) -> None:
    run_id = "run-" + "x" * 220
    run_dir = tmp_path / run_id
    _io_path(run_dir / "evaluation").mkdir(parents=True)
    _io_path(run_dir / "run_record.json").write_text(
        json.dumps({"status": "completed_valid_agent_failure"}), encoding="utf-8"
    )
    _io_path(run_dir / "evaluation" / "summary.json").write_text(
        json.dumps({"resolved": False}), encoding="utf-8"
    )
    plan = _plan()
    plan["cells"] = [{**plan["cells"][0], "run_id": run_id}]
    plan["requested_cells"] = 1

    cells = collect_cells(plan, tmp_path)

    assert len(cells) == 1
    assert cells[0].valid is True


def test_final_publication_requires_exact_full_gate(tmp_path: Path) -> None:
    cells = collect_cells(_plan(), tmp_path)
    assert not final_publication_ready(
        _plan(), {"status": "FROZEN", "candidate_blockers": []}, cells
    )


def test_sample_characteristics_adapter_matches_manuscript_contract(tmp_path: Path) -> None:
    _write_run(tmp_path, "run-1", resolved=True)
    _write_run(tmp_path, "run-2", resolved=False)
    frame = sample_characteristics(
        collect_cells(_plan(), tmp_path),
        manually_labeled_failures=1,
        double_coded_traces=1,
        primary_stage_agreement=0.75,
    ).set_index("statistic")

    assert frame.loc["Valid local trajectories", "value"] == 2
    assert frame.loc["Successful trajectories", "value"] == 1
    assert frame.loc["Failed trajectories", "value"] == 1
    assert frame.loc["Median normalized events where recorded [IQR]", "value"] == "10.0 [9.0--11.0]"


def test_sample_characteristics_recognizes_embedded_local_deployment_and_missing_events(
    tmp_path: Path,
) -> None:
    _write_run(tmp_path, "run-1", resolved=True)
    _write_run(tmp_path, "run-2", resolved=False)
    _set_run_field(tmp_path, "run-1", "deployment", "wsl2_cuda_local_api")
    _set_run_field(tmp_path, "run-2", "deployment", "wsl2_cuda_local_api")
    _set_run_field(tmp_path, "run-2", "normalized_event_count", None)

    cells = collect_cells(_plan(), tmp_path)
    frame = sample_characteristics(
        cells,
        manually_labeled_failures=1,
        double_coded_traces=1,
        primary_stage_agreement=0.75,
    ).set_index("statistic")

    assert cells[1].normalized_event_count is None
    assert frame.loc["Valid local trajectories", "value"] == 2
    assert frame.loc["Valid API robustness trajectories", "value"] == 0
    assert frame.loc["Median normalized events where recorded [IQR]", "value"] == "8.0 [8.0--8.0]"


def test_final_table_renderer_is_schema_checked_and_deterministic(tmp_path: Path) -> None:
    _write_run(tmp_path, "run-1", resolved=True)
    _write_run(tmp_path, "run-2", resolved=False)
    cells = collect_cells(_plan(), tmp_path)
    provenance = {
        "analysis_commit": "abc123",
        "run_manifest_sha256": "1" * 64,
        "dataset_revision": "dataset@revision",
        "model_revision": "model@revision",
        "agent_revision": "agent@revision",
        "protocol_freeze_id": "protocol-v1",
        "generated_at_utc": "2026-09-07T00:00:00Z",
    }
    contracts = load_contracts()
    early_warning_fixture = pd.DataFrame(
        [
            {
                "method": "fixture_method",
                "checkpoint": checkpoint,
                "auroc": 0.5,
                "auprc": 0.4,
                "brier": 0.25,
                "ece": 0.1,
                "alert_precision": 0.6,
                "median_lead_steps": 2.0,
                "median_lead_minutes": 1.0,
            }
            for checkpoint in (0.25, 0.5, 0.75, 1.0)
        ]
    )
    failure_prediction_fixture = pd.DataFrame(
        [
            {
                "method": "fixture_method",
                "auroc": 0.5,
                "auprc": 0.4,
                "brier": 0.25,
                "nll": 0.69,
                "ece": 0.1,
                "ace": 0.1,
            }
        ]
    )
    condition_robustness_fixture = pd.DataFrame(
        [
            {
                "condition": condition,
                "best_baseline_name": "fixture_baseline",
                "best_baseline_auroc": 0.5,
                "best_baseline_ece": 0.1,
                "tracecalib_auroc": 0.5,
                "tracecalib_ece": 0.1,
                "delta_auroc": 0.0,
                "delta_ece": 0.0,
                "resolved_rate": 0.5,
                "valid_runs": 2,
            }
            for condition in (
                "clean_in_distribution",
                "ambiguous_specification",
                "retrieval_degradation",
                "held_out_repositories",
                "held_out_agent",
                "held_out_local_model",
                "api_robustness_subset",
            )
        ]
    )
    ablation_fixture = pd.DataFrame(
        [
            {
                "variant": "fixture_variant",
                "auroc": 0.5,
                "brier": 0.25,
                "ece": 0.1,
                "stage_macro_f1": 0.4,
                "control_utility": 0.0,
            }
        ]
    )
    model_portability_fixture = pd.DataFrame(
        [
            {
                "target_model": "fixture_model",
                "access_regime": "local",
                "evaluation_mode": "held_out_family",
                "valid_n": 2,
                "auroc": 0.5,
                "auprc": 0.4,
                "brier": 0.25,
                "ece": 0.1,
                "calibration_slope": 1.0,
                "calibration_intercept": 0.0,
                "auroc_retention": 1.0,
                "ece_degradation": 0.0,
                "success_cost_area_delta": 0.0,
            }
        ]
    )
    selective_control_fixture = pd.DataFrame(
        [
            {
                "policy": "tracecalib_stage_aware",
                "cost_vector": "balanced",
                "resolved_rate": 0.5,
                "failure_rate": 0.5,
                "abstention_rate": 0.1,
                "added_tokens": 10.0,
                "added_tests": 1.0,
                "wall_time": 20.0,
                "estimated_cost": 0.1,
                "utility": 0.2,
            }
        ]
    )
    action_effectiveness_fixture = pd.DataFrame(
        [
            {
                "action": "broaden_retrieval",
                "eligible": 10,
                "invoked": 8,
                "useful": 3,
                "precision": 0.375,
                "paired_success_lift": 0.1,
                "added_cost": 0.2,
            }
        ]
    )
    stage_attribution_fixture = pd.DataFrame(
        [
            {
                "method": "fixture",
                "domain": "fixture",
                "macro_f1": 0.5,
                "top1": 0.5,
                "top2": 0.8,
                "stage_ece": 0.1,
            }
        ]
    )
    decomposition_fixture = pd.DataFrame(
        [
            {
                "failure_family": "fixture",
                "uncertainty_component": "retrieval",
                "median_standardized_score": 0.2,
                "iqr_low": 0.1,
                "iqr_high": 0.3,
                "effect_size": 0.2,
                "adjusted_p": 0.5,
            }
        ]
    )
    aidev_fixture = pd.DataFrame(
        [
            {
                "review_category": "retrieval",
                "prevalence": 0.4,
                "classifier_f1": 0.5,
                "merge_odds_ratio": 1.1,
                "revision_rate_ratio": 1.2,
                "review_time_ratio": 1.3,
                "human_intervention_odds_ratio": 1.4,
            }
        ]
    )
    for name, frame in (
        ("run_accounting", run_accounting(cells)),
        (
            "sample_characteristics",
            sample_characteristics(
                cells,
                manually_labeled_failures=1,
                double_coded_traces=1,
                primary_stage_agreement=0.75,
            ),
        ),
        ("failure_prediction", failure_prediction_fixture),
        ("early_warning", early_warning_fixture),
        ("condition_robustness", condition_robustness_fixture),
        ("selective_control", selective_control_fixture),
        ("action_effectiveness", action_effectiveness_fixture),
        ("stage_attribution", stage_attribution_fixture),
        ("decomposition", decomposition_fixture),
        ("aidev", aidev_fixture),
        ("ablation", ablation_fixture),
        ("model_portability", model_portability_fixture),
        ("resource_cost", resource_cost(cells)),
    ):
        first = tmp_path / "first" / name
        second = tmp_path / "second" / name
        write_table(frame, first, contract=contracts[name], provenance=provenance)
        write_table(frame, second, contract=contracts[name], provenance=provenance)
        for suffix in (".long.csv", ".formatted.csv", ".json", ".tex", ".provenance.json"):
            assert first.with_suffix(suffix).read_bytes() == second.with_suffix(suffix).read_bytes()
        metadata = json.loads(first.with_suffix(".provenance.json").read_text())
        assert metadata["manuscript_slot"] in {
            "tab:run-accounting",
            "tab:sample-characteristics",
            "tab:failure-prediction",
            "tab:early-warning",
            "tab:condition-robustness",
            "tab:control",
            "tab:action-effectiveness",
            "tab:attribution",
            "tab:decomposition",
            "tab:aidev",
            "tab:ablation",
            "tab:model-portability",
            "tab:cost",
        }

    invalid = {**provenance, "dataset_revision": None}
    with pytest.raises(ValueError, match="empty provenance"):
        write_table(
            run_accounting(cells),
            tmp_path / "invalid" / "run_accounting",
            contract=contracts["run_accounting"],
            provenance=invalid,
        )
