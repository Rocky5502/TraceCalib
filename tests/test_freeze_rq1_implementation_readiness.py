from __future__ import annotations

from pathlib import Path

import pytest

from scripts.freeze_rq1_implementation_readiness import ALL_METHODS, freeze_contract


def _readiness() -> dict[str, object]:
    return {
        "status": "READY",
        "sealed_test_outcomes_loaded": False,
        "accepted_feature_runs": 10,
        "accepted_checkpoint_rows": 40,
        "train_outcome_runs": 4,
        "calibration_outcome_runs": 3,
        "methods": {
            name: {"status": "READY", "required_fields": [f"feature_{name}"]}
            for name in ALL_METHODS
        },
    }


def test_freeze_records_all_methods_and_fail_closed_partition_contract(tmp_path: Path) -> None:
    source = tmp_path / "model.py"
    source.write_text("# frozen\n", encoding="utf-8")
    payload = freeze_contract(_readiness(), implementation_commit="2d71d3b", model_source=source)
    assert payload["status"] == "FROZEN_IMPLEMENTATION_READINESS"
    assert set(payload["methods"]) == ALL_METHODS
    assert payload["global_partition_contract"]["fit"] == "train"
    assert payload["global_partition_contract"]["calibration_and_threshold_selection"] == (
        "calibration"
    )
    assert payload["sealed_test_outcomes_loaded"] is False


def test_freeze_rejects_opened_test_outcomes(tmp_path: Path) -> None:
    source = tmp_path / "model.py"
    source.write_text("# frozen\n", encoding="utf-8")
    readiness = _readiness()
    readiness["sealed_test_outcomes_loaded"] = True
    with pytest.raises(ValueError, match="must remain unopened"):
        freeze_contract(readiness, implementation_commit="2d71d3b", model_source=source)
