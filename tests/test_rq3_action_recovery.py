import pytest

from tracecalib.control.rq3 import ResourceUsage
from tracecalib.control.rq3_action_recovery import ActionReply, admit_action, single_action

ONE = "Plan for this step.\n```mswea_bash_command\nprintf fixture\n```"
TWO = ONE + "\n```mswea_bash_command\nprintf alternative\n```"
QUOTE = ResourceUsage(input_tokens=120, output_tokens=512, wall_seconds=4)
ACTUAL = ResourceUsage(input_tokens=100, output_tokens=50, wall_seconds=2)


@pytest.mark.parametrize("content", ["", TWO, ONE[:-3], ONE + "\n```text\nextra\n```"])
def test_action_parser_rejects_missing_ambiguous_or_unclosed_fences(content):
    assert single_action(content) is None


def test_one_neutral_retry_accounts_both_calls_and_withholds_first_action():
    notices = []

    def query(notice, limit):
        assert limit == 512
        notices.append(notice)
        return ActionReply(ONE if notice else TWO, "stop", ACTUAL)

    budget = ResourceUsage(input_tokens=220, output_tokens=562, wall_seconds=6)
    record = admit_action(budget, lambda _: QUOTE, query)
    assert record.command == "printf fixture"
    assert [row.status for row in record.attempts] == ["INVALID_ACTION", "ACCEPTED"]
    assert record.usage == ResourceUsage(input_tokens=200, output_tokens=100, wall_seconds=4)
    assert notices[0] is None and "printf" not in notices[1]


def test_second_invalid_reply_stops_without_selecting_an_action():
    budget = ResourceUsage(input_tokens=220, output_tokens=562, wall_seconds=6)
    result = admit_action(budget, lambda _: QUOTE, lambda *_: ActionReply(TWO, "stop", ACTUAL))
    assert result.status == "INVALID_ACTION"
    assert result.command is None and len(result.attempts) == 2


def test_retry_requires_full_reservation_even_for_a_truncated_valid_looking_reply():
    result = admit_action(QUOTE, lambda _: QUOTE, lambda *_: ActionReply(ONE, "length", ACTUAL))
    assert result.status == "BUDGET_EXHAUSTED"
    assert result.command is None and result.usage == ACTUAL and len(result.attempts) == 1


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (ActionReply(ONE, None, None, False), "UNSETTLED_USAGE"),
        (ActionReply(ONE, None, ACTUAL, False), "INFRASTRUCTURE_STOP"),
        (ActionReply(ONE, "stop", ResourceUsage(output_tokens=513)), "RESERVATION_EXCEEDED"),
    ],
)
def test_accounting_or_transport_failure_cannot_authorize_an_action_or_retry(reply, status):
    result = admit_action(QUOTE, lambda _: QUOTE, lambda *_: reply)
    assert result.status == status and result.command is None and len(result.attempts) == 1
    assert result.attempts[0].reserved == QUOTE
