from __future__ import annotations

from scripts.freeze_amendment_03_level2_candidate_order import _rank, build_order


def _row(instance_id: str, difficulty: str, repo: str = "astropy/astropy") -> dict[str, str]:
    return {
        "instance_id": instance_id,
        "repo": repo,
        "base_commit": f"commit-{instance_id}",
        "version": "5.1",
        "difficulty": difficulty,
        "problem_statement": "Observed defect.\nThis should instead return the documented value.\n",
    }


def test_build_order_uses_both_equally_nearest_bands_and_frozen_hash_rank() -> None:
    rows = [
        _row("eligible-low", "<15 min fix"),
        _row("eligible-high", "1-4 hours"),
        _row("selected-low", "<15 min fix"),
        _row("used-high", "1-4 hours"),
        _row("same-band", "15 min - 1 hour"),
        _row("far", ">4 hours"),
        _row("other-repo", "<15 min fix", repo="django/django"),
    ]
    eligible, excluded = build_order(
        source={
            "repo": "astropy/astropy",
            "partition": "test",
            "difficulty": "15 min - 1 hour",
        },
        rows=rows,
        selected_instances={"selected-low"},
        used_instances={"used-high"},
    )

    expected = sorted(
        ["eligible-low", "eligible-high"], key=lambda instance_id: (_rank(instance_id), instance_id)
    )
    assert [row["instance_id"] for row in eligible] == expected
    assert [row["screen_order"] for row in eligible] == [1, 2]
    assert {row["candidate_difficulty_band"] for row in eligible} == {
        "<15 min fix",
        "1-4 hours",
    }
    reasons = {row["instance_id"]: row["exclusion_reasons"] for row in excluded}
    assert reasons["selected-low"] == ["selected_frozen_study_task"]
    assert reasons["used-high"] == ["already_used_by_frozen_replacement"]
    assert "same-band" not in reasons
    assert "far" not in reasons


def test_build_order_records_transformation_hashes_without_issue_text() -> None:
    eligible, _ = build_order(
        source={
            "repo": "astropy/astropy",
            "partition": "test",
            "difficulty": "15 min - 1 hour",
        },
        rows=[_row("eligible", "<15 min fix")],
        selected_instances=set(),
        used_instances=set(),
    )

    transform = eligible[0]["ambiguity_transform"]
    assert transform["available"] is True
    assert transform["clean_problem_sha256"] != transform["transformed_problem_sha256"]
    assert "problem_statement" not in eligible[0]
