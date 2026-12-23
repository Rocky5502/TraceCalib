from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.refresh_accepted_rq1_rq2 import accepted_run_ids, rq1_audit, rq2_audit


def test_accepted_manifest_excludes_replaced_original_and_matches_accounting(
    tmp_path: Path,
) -> None:
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "cells": [
                    {"run_id": "study-accepted", "passed": True, "valid": True},
                    {"run_id": "study-replaced", "passed": True, "valid": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    accounting = tmp_path / "accounting.json"
    accounting.write_text(json.dumps({"accepted_valid_observations": 2}), encoding="utf-8")
    ledger = tmp_path / "ledger.csv"
    pd.DataFrame(
        [
            {
                "run_id": "study-carry",
                "valid": True,
                "status": "completed_valid_agent_failure",
                "record_sha256": "a",
                "evaluation_sha256": "b",
            },
            {
                "run_id": "study-replaced",
                "valid": True,
                "status": "completed_valid_success",
                "record_sha256": "c",
                "evaluation_sha256": "d",
            },
            {
                "run_id": "pilot-ignore",
                "valid": True,
                "status": "completed_valid_success",
                "record_sha256": "e",
                "evaluation_sha256": "f",
            },
        ]
    ).to_csv(ledger, index=False)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "cells": [
                    {"run_id": "study-carry"},
                    {"run_id": "study-replaced"},
                ]
            }
        ),
        encoding="utf-8",
    )
    replacements = tmp_path / "replacements.json"
    replacements.write_text(
        json.dumps(
            {
                "relationships": [
                    {"original_run_id": "study-replaced", "replacement_run_id": "replacement"}
                ]
            }
        ),
        encoding="utf-8",
    )

    ids, manifest = accepted_run_ids(
        [audit],
        accounting_path=accounting,
        carry_forward_ledger=ledger,
        plan_path=plan,
        replacement_manifest_path=replacements,
    )
    assert ids == ["study-accepted", "study-carry"]
    assert manifest["accepted_valid_run_count"] == 2
    assert manifest["governed_technical_exclusions_are_outcomes"] is False
    assert manifest["superseded_historical_audit_run_ids_excluded"] == ["study-replaced"]


def test_accepted_manifest_fails_closed_on_accounting_mismatch(tmp_path: Path) -> None:
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps({"cells": [{"run_id": "run", "passed": True, "valid": True}]}),
        encoding="utf-8",
    )
    accounting = tmp_path / "accounting.json"
    accounting.write_text(json.dumps({"accepted_valid_observations": 2}), encoding="utf-8")
    ledger = tmp_path / "ledger.csv"
    pd.DataFrame(
        columns=["run_id", "valid", "status", "record_sha256", "evaluation_sha256"]
    ).to_csv(ledger, index=False)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"cells": []}), encoding="utf-8")
    replacements = tmp_path / "replacements.json"
    replacements.write_text(json.dumps({"relationships": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="expected 2"):
        accepted_run_ids(
            [audit],
            accounting_path=accounting,
            carry_forward_ledger=ledger,
            plan_path=plan,
            replacement_manifest_path=replacements,
        )


def test_readiness_audits_report_counts_and_honest_partial_methods() -> None:
    base = {
        "run_id": "r1",
        "task_id": "t1",
        "model_id": "model",
        "model_revision": "rev",
        "agent_id": "agent",
        "condition": "clean",
        "seed": 1,
        "repository": "org/repo",
        "partition": "train",
        "checkpoint": 0.25,
        "event_count": 1,
        "unique_stage_count": 1,
        "stage_transition_rate": 0.0,
        "input_tokens": 1,
        "output_tokens": 1,
        "tool_error_fraction": 0.0,
        "action_repeat_rate": 0.0,
        "uncertainty_mean_verbal_confidence": 0.5,
        "uncertainty_mean_mean_token_logprob": -0.5,
        "uncertainty_mean_mean_token_entropy": 0.5,
        "uncertainty_mean_self_consistency": 0.5,
        "uncertainty_mean_sample_disagreement": 0.5,
    }
    rq1 = pd.DataFrame([base])
    outcomes = pd.DataFrame([base | {"resolved": False}])
    stage = pd.DataFrame([base | {"stage": "generation", "stage_fraction": 1.0}])

    first = rq1_audit(rq1, outcomes)
    second = rq2_audit(stage)
    assert first["method_readiness"]["verbal_confidence"]["status"] == "READY"
    assert first["method_readiness"]["tracecalib_se"]["status"] == "PARTIAL"
    assert second["method_readiness"]["stage_attribution_model"]["status"] == "BLOCKED"
    assert second["method_readiness"]["top_1"]["status"] == "PARTIAL"
