from __future__ import annotations

import pytest

from scripts.freeze_amendment_02_level2_clean_reserve_order import build_order


def _candidate(instance: str, rank: str, position: int) -> dict[str, object]:
    return {
        "instance_id": instance,
        "repo": "pydata/xarray",
        "base_commit": f"commit-{instance}",
        "version": "0.12",
        "difficulty": "15 min - 1 hour",
        "deterministic_rank": rank,
        "reserve_position": position,
    }


def _prior_screen(feasible: bool = False) -> dict[str, object]:
    return {
        "outcome_independent": True,
        "inference_performed": False,
        "technical_screen": [
            {
                "instance_id": "pydata__xarray-6744",
                "condition": "clean",
                "feasible": feasible,
                "reasons": ["min_joint_primary_context_tokens>=12000"],
                "lengths": {"min_joint_primary_context_tokens": 12_105},
            }
        ],
    }


def test_build_order_excludes_used_reserved_and_prior_failed_candidates() -> None:
    candidates = [
        _candidate("prior", "01", 1),
        _candidate("used", "02", 2),
        _candidate("reserved", "03", 3),
        _candidate("eligible-b", "05", 5),
        _candidate("eligible-a", "04", 4),
    ]
    candidates[0]["instance_id"] = "pydata__xarray-6744"
    eligible, excluded = build_order(
        source={
            "repo": "pydata/xarray",
            "partition": "train",
            "difficulty": "1-4 hours",
        },
        frozen_band_candidates=candidates,
        selected_instances=set(),
        used_instances={"used"},
        other_governed_reservations={"reserved"},
        prior_screen=_prior_screen(),
    )

    assert [row["instance_id"] for row in eligible] == ["eligible-a", "eligible-b"]
    assert [row["screen_order"] for row in eligible] == [1, 2]
    reasons = {row["instance_id"]: row["exclusion_reasons"] for row in excluded}
    assert reasons["pydata__xarray-6744"] == ["prior_level2_candidate_infeasible"]
    assert reasons["used"] == ["already_used_by_level1_replacement"]
    assert reasons["reserved"] == ["reserved_by_other_amendment02_group"]


def test_build_order_rejects_changed_prior_infeasibility_evidence() -> None:
    with pytest.raises(ValueError, match="evidence changed"):
        build_order(
            source={
                "repo": "pydata/xarray",
                "partition": "train",
                "difficulty": "1-4 hours",
            },
            frozen_band_candidates=[_candidate("candidate", "01", 1)],
            selected_instances=set(),
            used_instances=set(),
            other_governed_reservations=set(),
            prior_screen=_prior_screen(feasible=True),
        )
