from scripts.run_rq3_v2_cohort_baseline import capture_at_half


def test_midpoint_is_after_sixth_completed_call_and_native_feedback() -> None:
    assert capture_at_half(6, 6, "user")
    assert capture_at_half(6, 6, "tool")
    assert not capture_at_half(6, 6, "assistant")
    assert not capture_at_half(6, 6, "exit")
    assert not capture_at_half(5, 6, "user")
    assert not capture_at_half(7, 6, "user")
