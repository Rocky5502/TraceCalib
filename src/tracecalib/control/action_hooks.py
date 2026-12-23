"""Bounded, auditable execution hooks for RQ3 action directives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tracecalib.control.rq3 import Action, ActionDirective


@dataclass(frozen=True)
class ActionHookResult:
    agent_id: str
    action: Action
    status: str
    handler: str | None
    model_calls_allowed: int
    public_tests_allowed: int
    payload: Any = None


def _static_result(agent_id: str, directive: ActionDirective) -> ActionHookResult | None:
    if directive.action is Action.CONTINUE:
        return ActionHookResult(agent_id, directive.action, "CONTINUE", None, 0, 0)
    if directive.action is Action.ABSTAIN:
        return ActionHookResult(agent_id, directive.action, "ABSTAINED", None, 0, 0)
    return None


def execute_mini_swe_action(
    agent: Any,
    directive: ActionDirective,
    *,
    observed_public_test_command: str | None = None,
    observed_test_failure: str | None = None,
) -> ActionHookResult:
    """Execute one bounded intervention against a live mini-SWE-agent object.

    The hook performs at most one additional model step or one observed public test.
    It never opens benchmark outcomes or hidden tests.
    """
    static = _static_result("mini_swe_agent", directive)
    if static is not None:
        return static
    if directive.requires_test_failure and not observed_test_failure:
        raise ValueError("action requires an observed public-test failure")
    if directive.action is Action.REEXECUTE:
        if not observed_public_test_command:
            raise ValueError("reexecute requires an observed public-test command")
        payload = agent.env.execute({"command": observed_public_test_command})
        return ActionHookResult(
            "mini_swe_agent", directive.action, "EXECUTED", "public_test", 0, 1, payload
        )

    # A terminal exit message is bookkeeping, not useful conversational context.
    if agent.messages and agent.messages[-1].get("role") == "exit":
        agent.messages.pop()
    instruction = directive.instruction
    if observed_test_failure:
        instruction += f"\nObserved public-test failure:\n{observed_test_failure}"
    message = agent.model.format_message(role="user", content=instruction)
    agent.add_messages(message)
    original_limit = int(agent.config.step_limit)
    if original_limit > 0 and original_limit <= int(agent.n_calls):
        agent.config.step_limit = int(agent.n_calls) + 1
    try:
        payload = agent.step()
    finally:
        agent.config.step_limit = original_limit
    return ActionHookResult(
        "mini_swe_agent", directive.action, "EXECUTED", "one_model_step", 1, 0, payload
    )


@dataclass(frozen=True)
class AgentlessActionCallbacks:
    rerun_localization: Callable[[str], Any]
    rerun_repair: Callable[[str], Any]
    run_observed_public_test: Callable[[], Any]


_AGENTLESS_LOCALIZATION_ACTIONS = {
    Action.CLARIFY_SPECIFICATION,
    Action.BROADEN_RETRIEVAL,
}
_AGENTLESS_REPAIR_ACTIONS = {
    Action.FIXED_RETRY,
    Action.TEST_FAILURE_REPAIR,
    Action.GENERIC_RETRY,
    Action.MORE_COMPUTE,
    Action.REGENERATE,
    Action.TARGETED_REPAIR,
}


def execute_agentless_action(
    callbacks: AgentlessActionCallbacks,
    directive: ActionDirective,
    *,
    observed_test_failure: str | None = None,
) -> ActionHookResult:
    """Dispatch one bounded action into Agentless's localization/repair stages."""
    static = _static_result("agentless", directive)
    if static is not None:
        return static
    if directive.requires_test_failure and not observed_test_failure:
        raise ValueError("action requires an observed public-test failure")
    instruction = directive.instruction
    if observed_test_failure:
        instruction += f"\nObserved public-test failure:\n{observed_test_failure}"
    if directive.action in _AGENTLESS_LOCALIZATION_ACTIONS:
        payload = callbacks.rerun_localization(instruction)
        return ActionHookResult(
            "agentless", directive.action, "EXECUTED", "localization", 1, 0, payload
        )
    if directive.action in _AGENTLESS_REPAIR_ACTIONS:
        payload = callbacks.rerun_repair(instruction)
        return ActionHookResult(
            "agentless", directive.action, "EXECUTED", "repair", 1, 0, payload
        )
    if directive.action is Action.REEXECUTE:
        payload = callbacks.run_observed_public_test()
        return ActionHookResult(
            "agentless", directive.action, "EXECUTED", "public_test", 0, 1, payload
        )
    return ActionHookResult(
        "agentless", directive.action, "UNSUPPORTED", None, 0, 0,
        "Agentless has no separately resumable planning stage",
    )
