from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts.rq5_siliconflow_agent_wiring import MANIFEST
from scripts.rq5_siliconflow_harness_gate import IDENTITY, read_attempt_counts, validate_candidate
from tracecalib.instrumentation.schema import TraceEvent


@pytest.fixture
def run_candidate() -> tuple[dict, dict, list[TraceEvent], list[dict]]:
    repo = Path(__file__).resolve().parents[1]
    cell = json.loads((repo / MANIFEST).read_bytes())["cells"][0]
    record = {key: cell[value] for key, value in IDENTITY.items()} | {
        "status": "completed_valid_agent_failure",
        "runner_scope": "rq5_siliconflow",
        "provider": f"siliconflow/{cell['family']}",
        "test_outcomes_read": False,
        "private_secret_scan_pass": True,
        "api_call_count": 5,
    }
    trace = [
        TraceEvent(
            **{key: cell[IDENTITY[key]] for key in ("run_id", "task_id", "agent_id", "model_id")},
            step_id=step,
            stage="specification",
            event_type="uncertainty_probe",
            provider=record["provider"],
            progress=progress,
            uncertainty={"verbal_confidence": 0.5},
        )
        for step, progress in enumerate((0.25, 0.5, 0.75, 1.0))
    ]
    trace.insert(
        0,
        trace[0].model_copy(
            update={
                "event_type": "response",
                "model_response_ref": "sha256:synthetic",
                "uncertainty": {},
            }
        ),
    )
    return (
        cell,
        record,
        trace,
        [
            {
                "instance_id": cell["instance_id"],
                "model_name_or_path": cell["model_id"],
                "model_patch": "",
            }
        ],
    )


def test_harness_gate_checks_trace_prediction_and_terminal_state(run_candidate: tuple) -> None:
    cell, record, trace, predictions = run_candidate
    validate_candidate(cell, record, trace, predictions, 5, 0)
    with pytest.raises(ValueError, match="checkpoints"):
        validate_candidate(cell, record, trace[:-1], predictions, 5, 0)
    with pytest.raises(ValueError, match="Provider attempt"):
        validate_candidate(cell, record, trace, predictions, 5, 1)
    with pytest.raises(ValueError, match="unevaluated"):
        validate_candidate(cell, record | {"status": "provider_failure"}, trace, predictions, 5, 0)
    with pytest.raises(ValueError, match="unevaluated"):
        validate_candidate(cell, record | {"resolved": False}, trace, predictions, 5, 0)
    with pytest.raises(ValueError, match="patch prediction"):
        validate_candidate(cell, record, trace, [], 5, 0)


def test_missing_ledger_does_not_get_created(tmp_path: Path) -> None:
    path = tmp_path / "budget.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        read_attempt_counts(path, "fixture")
    assert not path.exists()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE attempts (run_id TEXT, status TEXT)")
        db.executemany(
            "INSERT INTO attempts VALUES (?, ?)",
            [("fixture", "transport_ok"), ("fixture", "reserved"), ("another", "transport_ok")],
        )
    assert read_attempt_counts(path, "fixture") == (1, 1)
