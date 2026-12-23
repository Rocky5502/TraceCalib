from __future__ import annotations

import pytest

from scripts.build_aidev_review_packets import AUTOMATION_PATTERN, actor_hash
from scripts.prepare_condition_manifest import _ambiguity_candidate
from scripts.profile_aidev_rq4 import annotation_split
from scripts.select_study_tasks import proportional_minimums


def test_ambiguity_candidate_ignores_template_comment() -> None:
    problem = (
        "A dtype conversion defect\n"
        "<!-- If this is a question, use the forum instead. -->\n"
        "### Expected behavior\n\n"
        "The result should preserve the original dtype.\n\n"
        "### Reproducer\n```python\nprint('example')\n```\n"
    )
    start, end, method = _ambiguity_candidate(problem)
    assert problem[start:end].strip() == "The result should preserve the original dtype."
    assert method == "remove_acceptance_line"


def test_ambiguity_candidate_refuses_weak_removal() -> None:
    with pytest.raises(ValueError, match="strong removable"):
        _ambiguity_candidate("A short title\n```python\nraise RuntimeError\n```\n")


def test_proportional_minimums_preserve_total_and_each_repo() -> None:
    allocations = {"large/repo": 20, "medium/repo": 10, "small/repo": 1}
    result = proportional_minimums(allocations, target=8, mandatory_repos=set(allocations))
    assert sum(result.values()) == 8
    assert all(value >= 1 for value in result.values())


def test_aidev_annotation_split_is_repo_deterministic() -> None:
    assert annotation_split(12345) == annotation_split(12345)
    assert annotation_split(12345) in {"development", "validation"}


def test_actor_packet_hashes_case_insensitively_and_flags_obvious_bot() -> None:
    assert actor_hash("ExampleUser") == actor_hash("exampleuser")
    assert AUTOMATION_PATTERN.search("review-helper[bot]")
    assert not AUTOMATION_PATTERN.search("ordinary-developer")
