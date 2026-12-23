from datetime import UTC, datetime

from tracecalib.instrumentation.schema import RunRecord, RunStatus, Stage, TraceEvent


def test_trace_event_minimal() -> None:
    event = TraceEvent(
        run_id="run-1",
        step_id=0,
        progress=0.25,
        stage=Stage.SPECIFICATION,
        event_type="model_response",
        agent_id="mini_swe_agent",
        model_id="Qwen/Qwen3-8B",
        provider="local",
        task_id="task-1",
        uncertainty={"specification": 0.4},
    )
    assert event.progress == 0.25
    assert event.stage is Stage.SPECIFICATION


def test_run_record_carries_execution_provenance() -> None:
    record = RunRecord(
        run_id="run-1",
        task_id="task-1",
        repository="owner/repo",
        repository_commit="abc123",
        benchmark_version="c104f84",
        dataset_revision="c104f84",
        agent_id="mini_swe_agent",
        agent_revision="deadbeef",
        model_id="Qwen/Qwen3-8B",
        model_revision="b968826",
        provider="local",
        deployment="transformers",
        condition="clean",
        seed=1,
        requested_at_utc=datetime.now(UTC),
        status=RunStatus.COMPLETED_VALID_SUCCESS,
    )
    assert record.repository_commit == "abc123"
