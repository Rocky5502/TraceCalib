import json

from tracecalib.adapters import AgentlessAdapter, MiniSweAgentAdapter
from tracecalib.adapters.base import AdapterContext
from tracecalib.instrumentation.redaction import redact_text, sha256_text
from tracecalib.instrumentation.schema import Stage


def context(agent: str) -> AdapterContext:
    return AdapterContext(
        run_id="run-1",
        task_id="repo__issue-1",
        repository="owner/repo",
        agent_id=agent,
        model_id="Qwen/Qwen3-8B",
        provider="local",
        seed=7,
    )


def test_mini_swe_maps_search_edit_and_test_stages() -> None:
    adapter = MiniSweAgentAdapter(context("mini_swe_agent"))
    events = adapter.normalize(
        [
            {"type": "tool", "command": "rg parser"},
            {"type": "edit", "command": "replace parser.py"},
            {"type": "tool", "command": "pytest -q"},
        ]
    )
    assert [event.stage for event in events] == [
        Stage.RETRIEVAL,
        Stage.GENERATION,
        Stage.EXECUTION,
    ]
    assert events[-1].normalized_progress == 1.0


def test_mini_swe_does_not_treat_testbed_path_as_execution() -> None:
    adapter = MiniSweAgentAdapter(context("mini_swe_agent"))
    events = adapter.normalize_messages(
        [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "issue"},
            {
                "role": "assistant",
                "content": "inspect the tree",
                "extra": {"actions": [{"command": "find /testbed -name '*.py'"}]},
            },
            {"role": "user", "content": "src/a.py\n", "extra": {}},
        ]
    )
    assert events[2].stage is Stage.RETRIEVAL
    assert events[3].stage is Stage.RETRIEVAL


def test_agentless_preserves_retrieval_references() -> None:
    adapter = AgentlessAdapter(context("agentless"))
    event = adapter.normalize([{"stage": "localization", "files": ["src/a.py"]}])[0]
    assert event.stage is Stage.RETRIEVAL
    assert event.retrieval_refs == ["src/a.py"]


def test_agentless_unwraps_singleton_response_container_for_reconstruction() -> None:
    adapter = AgentlessAdapter(context("agentless"))
    events = adapter.normalize_pipeline(
        {
            "found_files": ["src/a.py"],
            "edit_loc_traj": {
                "prompt": "find the edit",
                "response": ["src/a.py:10"],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        },
        {},
    )

    assert len(events) == 1
    assert events[0].model_response_ref == f"sha256:{sha256_text('src/a.py:10')}"
    assert events[0].metadata["response_container"] == "list"
    assert events[0].metadata["response_count"] == 1


def test_agentless_expands_multiple_raw_responses_without_hashing_the_list() -> None:
    adapter = AgentlessAdapter(context("agentless"))
    events = adapter.normalize_pipeline(
        {
            "found_files": ["src/a.py"],
            "edit_loc_traj": {
                "prompt": "find the edit",
                "response": ["first", "second"],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            },
        },
        {},
    )

    assert [event.model_response_ref for event in events] == [
        f"sha256:{sha256_text('first')}",
        f"sha256:{sha256_text('second')}",
    ]
    assert events[0].input_tokens == 10
    assert events[1].input_tokens == 0


def test_agentless_recovers_unparsed_response_from_request_log() -> None:
    adapter = AgentlessAdapter(context("agentless"))

    events = adapter.normalize_request_records(
        [
            {
                "messages_sha256": "prompt-hash",
                "response_sha256": "response-envelope-hash",
                "choice_metrics": [
                    {
                        "content_sha256": "response-content-hash",
                        "mean_token_entropy": 0.2,
                    }
                ],
                "input_tokens": 123,
                "output_tokens": 45,
                "sample_uncertainty_requested": False,
            },
            {
                "response_sha256": "probe-hash",
                "sample_uncertainty_requested": True,
            },
        ]
    )

    assert len(events) == 1
    assert events[0].stage == Stage.RETRIEVAL
    assert events[0].prompt_hash == "prompt-hash"
    assert events[0].model_response_ref == "sha256:response-content-hash"
    assert events[0].input_tokens == 123
    assert events[0].output_tokens == 45
    assert events[0].metadata["response_container"] == "request_log_fallback"
    assert events[0].metadata["request_response_hash"] == "response-envelope-hash"


def test_redaction_removes_common_token_shapes() -> None:
    fake_token = "sk-" + "abcdefghijklmnopqrstuv"
    payload = json.dumps({"token": fake_token})
    assert "sk-" not in redact_text(payload)
