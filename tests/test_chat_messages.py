from tracecalib.providers.chat_messages import mistral_alternating_messages


def test_mistral_messages_merge_adjacent_user_observations() -> None:
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "command"},
        {"role": "user", "content": "first observation"},
        {"role": "user", "content": "second observation"},
        {"role": "exit", "content": "exit observation"},
    ]

    normalized, changes = mistral_alternating_messages(messages)

    assert [message["role"] for message in normalized] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert normalized[-1]["content"] == (
        "first observation\n\nsecond observation\n\nexit observation"
    )
    assert changes == 3


def test_mistral_messages_leave_valid_history_unchanged() -> None:
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "follow-up"},
    ]

    normalized, changes = mistral_alternating_messages(messages)

    assert normalized == messages
    assert changes == 0
