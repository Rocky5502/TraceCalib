import pytest

from scripts.prepare_rq5_siliconflow_scale_conditions import propose


def test_candidate_removes_only_the_pinned_span() -> None:
    issue = "Symptom\r\n\r\nSuggested change.\r\n\r\nEnvironment\r\n"

    start, end, candidate = propose(issue, "Suggested change.", "Environment")

    assert issue[start:end] == "Suggested change."
    assert candidate == "Symptom\r\n\r\n\r\n\r\nEnvironment\r\n"


@pytest.mark.parametrize("issue", ["No anchor.", "Suggested. Suggested."])
def test_candidate_fails_on_missing_or_duplicate_anchor(issue: str) -> None:
    with pytest.raises(ValueError, match="missing or duplicated"):
        propose(issue, "Suggested.", None)


def test_candidate_cannot_leave_a_new_unclosed_fence() -> None:
    with pytest.raises(ValueError, match="unclosed"):
        propose("Symptom\n```\nExample\nEnd information\n```", "End information", None)
