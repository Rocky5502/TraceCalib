"""Policy-independent command admission for a prospective RQ3 recovery."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, fields

from tracecalib.control.rq3 import ResourceUsage

_ACTION = re.compile(r"^```mswea_bash_command[ \t]*\n(.*?)\n```[ \t]*$", re.MULTILINE | re.DOTALL)
_RETRY_NOTICE = (
    "The response did not satisfy the action format. Return exactly one nonempty "
    "mswea_bash_command fenced block. Do not include other fenced blocks."
)
MAX_ATTEMPTS = 2
MAX_COMPLETION_TOKENS_PER_ATTEMPT = 512
_RESOURCE_NAMES = tuple(field.name for field in fields(ResourceUsage))


@dataclass(frozen=True)
class ActionReply:
    content: str
    finish_reason: str | None
    usage: ResourceUsage | None
    transport_ok: bool = True


@dataclass(frozen=True)
class ActionAttempt:
    status: str
    reserved: ResourceUsage
    usage: ResourceUsage | None


@dataclass(frozen=True)
class ActionAdmission:
    status: str
    command: str | None
    usage: ResourceUsage
    attempts: tuple[ActionAttempt, ...]


def single_action(content: str) -> str | None:
    """Accept exactly one complete nonempty action fence even when prose surrounds it."""
    text = content.replace("\r\n", "\n")
    if text.count("```") != 2 or "\x00" in text or "\r" in text:
        return None
    match = _ACTION.search(text)
    return match[1].strip() or None if match else None


def _sum_usage(left: ResourceUsage, right: ResourceUsage) -> ResourceUsage:
    return ResourceUsage(**{
        key: getattr(left, key) + getattr(right, key) for key in _RESOURCE_NAMES
    })


def _fits(usage: ResourceUsage, ceiling: ResourceUsage) -> bool:
    return all(getattr(usage, key) <= getattr(ceiling, key) for key in _RESOURCE_NAMES)


def admit_action(
    budget: ResourceUsage,
    reserve: Callable[[str | None], ResourceUsage],
    query: Callable[[str | None, int], ActionReply],
) -> ActionAdmission:
    """Admit a command without executing it. Both attempts count toward one passed-in budget.

    The caller supplies one deterministic, preflighted request per invocation, with transport
    retries disabled. It keeps the base prefix intact and adds only the supplied retry notice.
    The reservation must cover the full completion limit and the other request resource bounds.
    A missing usage receipt leaves a reservation unsettled and bars additional attempts.
    """
    attempts: list[ActionAttempt] = []
    used = ResourceUsage()
    notice = None
    for _ in range(MAX_ATTEMPTS):
        reservation = reserve(notice)
        if (
            reservation.output_tokens != MAX_COMPLETION_TOKENS_PER_ATTEMPT
            or reservation.input_tokens <= 0
            or reservation.wall_seconds <= 0
            or reservation.tests != 0
        ):
            raise ValueError("reservation must cover one bounded model request")
        if not _fits(_sum_usage(used, reservation), budget):
            return ActionAdmission("BUDGET_EXHAUSTED", None, used, tuple(attempts))
        reply = query(notice, MAX_COMPLETION_TOKENS_PER_ATTEMPT)
        if reply.usage is None:
            attempts.append(ActionAttempt("UNSETTLED_USAGE", reservation, None))
            return ActionAdmission("UNSETTLED_USAGE", None, used, tuple(attempts))
        used = _sum_usage(used, reply.usage)
        if not _fits(reply.usage, reservation):
            attempts.append(ActionAttempt("RESERVATION_EXCEEDED", reservation, reply.usage))
            return ActionAdmission("RESERVATION_EXCEEDED", None, used, tuple(attempts))
        if not reply.transport_ok:
            attempts.append(ActionAttempt("INFRASTRUCTURE_STOP", reservation, reply.usage))
            return ActionAdmission("INFRASTRUCTURE_STOP", None, used, tuple(attempts))
        command = single_action(reply.content) if reply.finish_reason == "stop" else None
        attempts.append(ActionAttempt("ACCEPTED" if command else "INVALID_ACTION", reservation,
                                      reply.usage))
        if command is not None:
            return ActionAdmission("ACCEPTED", command, used, tuple(attempts))
        notice = _RETRY_NOTICE
    return ActionAdmission("INVALID_ACTION", None, used, tuple(attempts))
