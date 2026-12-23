from scripts.freeze_context_feasibility_reserve_order import reserve_rank


def test_reserve_rank_is_deterministic_and_instance_specific() -> None:
    first = reserve_rank("pytest-dev__pytest-1")
    assert first == reserve_rank("pytest-dev__pytest-1")
    assert first != reserve_rank("pytest-dev__pytest-2")
    assert len(first) == 64
