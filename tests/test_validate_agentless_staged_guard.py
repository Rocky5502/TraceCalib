from scripts.validate_agentless_staged_guard import (
    FILE_LOCALIZATION_PATH,
    runtime_feasible,
    staged_guard_feasible,
)


def _row(path: str, tokens: int) -> dict[str, object]:
    return {"path": path, "tokens": tokens}


def test_guard_accepts_completed_stage1_with_safe_downstream_contexts() -> None:
    rows = [
        _row(FILE_LOCALIZATION_PATH, 500),
        _row("/localization/related_loc_traj/0", 11_999),
        _row("/repair/traj/0", 4_000),
    ]
    assert staged_guard_feasible(rows) == (
        True,
        "all_realized_post_localization_contexts_at_or_below_cap",
    )
    assert runtime_feasible(rows) is True


def test_guard_accepts_exact_cap() -> None:
    rows = [
        _row(FILE_LOCALIZATION_PATH, 500),
        _row("/localization/edit_loc_traj", 12_000),
    ]
    feasible, reason = staged_guard_feasible(rows)
    assert feasible is True
    assert reason.endswith("at_or_below_cap")
    assert runtime_feasible(rows) is True


def test_guard_rejects_above_cap_before_send() -> None:
    rows = [
        _row(FILE_LOCALIZATION_PATH, 500),
        _row("/localization/edit_loc_traj", 12_001),
    ]
    feasible, reason = staged_guard_feasible(rows)
    assert feasible is False
    assert reason.endswith(">12000")
    assert runtime_feasible(rows) is False


def test_guard_fails_closed_when_stage1_did_not_complete() -> None:
    assert staged_guard_feasible([]) == (
        False,
        "stage1_file_localization_not_completed",
    )
    assert runtime_feasible([]) is False


def test_empty_selection_path_can_terminate_safely_after_stage1() -> None:
    rows = [_row(FILE_LOCALIZATION_PATH, 700)]
    assert staged_guard_feasible(rows)[0] is True
    assert runtime_feasible(rows) is True
