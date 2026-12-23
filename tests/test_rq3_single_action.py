import json

import pytest

from tracecalib.control.rq3_single_action import decode_action, recovery_wire_text


def test_structured_action_preserves_shell_quoting():
    command = """printf '%s' "value with spaces" """
    command = command.rstrip()
    wire = json.dumps({"command": command})
    assert decode_action(wire, "stop") == command
    assert recovery_wire_text(wire, "stop") == f"```mswea_bash_command\n{command}\n```"
    assert not recovery_wire_text(wire, "length")


@pytest.mark.parametrize("reply", [
    '{"command":"a","command":"b"}',
    '{"command":"a","extra":"b"}',
    '{"command":"a"} {"command":"b"}',
    '{"command":["a","b"]}',
    '{"command":{"command":"a"}}',
    '{"command":"a\\nb"}',
    '{"command":"a\\u0000b"}',
    '{"command":"   "}',
    '{"command":"unterminated',
])
def test_structured_action_rejects_partial_or_ambiguous_output(reply):
    assert decode_action(reply, "stop") is None
