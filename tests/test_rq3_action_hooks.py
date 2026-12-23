from __future__ import annotations

from types import SimpleNamespace

import pytest

from tracecalib.control.action_hooks import (
    AgentlessActionCallbacks,
    execute_agentless_action,
    execute_mini_swe_action,
)
from tracecalib.control.rq3 import Action, ActionDirective
from tracecalib.instrumentation.schema import Stage


class _FakeModel:
    def format_message(self, *, role: str, content: str) -> dict[str, str]:
        return {"role": role, "content": content}


class _FakeEnvironment:
    def execute(self, action: dict[str, str]) -> dict[str, object]:
        return {"returncode": 0, "command": action["command"]}


class _FakeMiniAgent:
    def __init__(self) -> None:
        self.model = _FakeModel()
        self.env = _FakeEnvironment()
        self.messages = [{"role": "exit", "content": "done"}]
        self.config = SimpleNamespace(step_limit=1)
        self.n_calls = 1

    def add_messages(self, *messages: dict[str, str]) -> None:
        self.messages.extend(messages)

    def step(self) -> list[dict[str, str]]:
        self.n_calls += 1
        return [{"role": "assistant", "content": "bounded continuation"}]


def _directive(action: Action, *, requires_test_failure: bool = False) -> ActionDirective:
    return ActionDirective(
        action,
        Stage.REPAIR,
        f"perform {action.value}",
        requires_test_failure=requires_test_failure,
    )


@pytest.mark.parametrize(
    "action",
    [
        Action.FIXED_RETRY,
        Action.TEST_FAILURE_REPAIR,
        Action.GENERIC_RETRY,
        Action.MORE_COMPUTE,
        Action.CLARIFY_SPECIFICATION,
        Action.BROADEN_RETRIEVAL,
        Action.REPLAN,
        Action.REGENERATE,
        Action.TARGETED_REPAIR,
    ],
)
def test_mini_hook_resumes_for_exactly_one_model_step(action: Action) -> None:
    agent = _FakeMiniAgent()
    result = execute_mini_swe_action(
        agent,
        _directive(
            action,
            requires_test_failure=action is Action.TEST_FAILURE_REPAIR,
        ),
        observed_test_failure=("public failure" if action is Action.TEST_FAILURE_REPAIR else None),
    )
    assert result.status == "EXECUTED"
    assert result.model_calls_allowed == 1
    assert agent.n_calls == 2
    assert agent.config.step_limit == 1
    assert agent.messages[0]["role"] == "user"


def test_mini_reexecute_uses_public_command_without_model_call() -> None:
    agent = _FakeMiniAgent()
    result = execute_mini_swe_action(
        agent,
        _directive(Action.REEXECUTE),
        observed_public_test_command="pytest tests/test_public.py",
    )
    assert result.handler == "public_test"
    assert result.model_calls_allowed == 0
    assert agent.n_calls == 1


@pytest.mark.parametrize(
    ("action", "expected_handler"),
    [
        (Action.CLARIFY_SPECIFICATION, "localization"),
        (Action.BROADEN_RETRIEVAL, "localization"),
        (Action.FIXED_RETRY, "repair"),
        (Action.TEST_FAILURE_REPAIR, "repair"),
        (Action.GENERIC_RETRY, "repair"),
        (Action.MORE_COMPUTE, "repair"),
        (Action.REGENERATE, "repair"),
        (Action.TARGETED_REPAIR, "repair"),
        (Action.REEXECUTE, "public_test"),
    ],
)
def test_agentless_dispatches_to_native_pipeline_stage(
    action: Action, expected_handler: str
) -> None:
    calls: list[tuple[str, str]] = []
    callbacks = AgentlessActionCallbacks(
        lambda instruction: calls.append(("localization", instruction)),
        lambda instruction: calls.append(("repair", instruction)),
        lambda: calls.append(("test", "")),
    )
    result = execute_agentless_action(
        callbacks,
        _directive(action, requires_test_failure=action is Action.TEST_FAILURE_REPAIR),
        observed_test_failure=("public failure" if action is Action.TEST_FAILURE_REPAIR else None),
    )
    assert result.handler == expected_handler
    assert calls[0][0] == expected_handler.replace("public_", "")


def test_agentless_fails_closed_for_unresumable_planning() -> None:
    callbacks = AgentlessActionCallbacks(lambda _: None, lambda _: None, lambda: None)
    result = execute_agentless_action(callbacks, _directive(Action.REPLAN))
    assert result.status == "UNSUPPORTED"


def test_test_failure_action_requires_observed_failure() -> None:
    callbacks = AgentlessActionCallbacks(lambda _: None, lambda _: None, lambda: None)
    with pytest.raises(ValueError, match="observed public-test failure"):
        execute_agentless_action(
            callbacks,
            _directive(Action.TEST_FAILURE_REPAIR, requires_test_failure=True),
        )
