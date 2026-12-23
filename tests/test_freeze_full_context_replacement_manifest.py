from pathlib import Path

from scripts.freeze_full_context_replacement_manifest import (
    select_first_eligible_reserve,
)


def test_cli_supports_separately_reserved_instances() -> None:
    script = Path("scripts/freeze_full_context_replacement_manifest.py").read_text(
        encoding="utf-8"
    )

    assert '"--reserved-instance"' in script
    assert "set(str(value) for value in args.reserved_instance)" in script


def _reserve(instance: str, position: int) -> dict[str, object]:
    return {
        "instance_id": instance,
        "reserve_position": position,
        "deterministic_rank": f"rank-{position}",
    }


def _evidence(instance: str, condition: str, feasible: bool) -> dict[str, object]:
    return {
        "instance_id": instance,
        "condition": condition,
        "feasible": feasible,
        "screen_sha256": f"screen-{instance}",
    }


def test_selection_stops_when_first_available_reserve_has_not_been_screened() -> None:
    selected, screen, blocker, checked = select_first_eligible_reserve(
        [_reserve("reserve-1", 1), _reserve("reserve-2", 2)],
        source_instance="source-1",
        condition="clean",
        evidence={
            ("source-1", "reserve-2", "clean"): _evidence(
                "reserve-2", "clean", True
            )
        },
        used_instances=set(),
    )
    assert selected is None
    assert screen is None
    assert blocker == "first_available_reserve_not_screened"
    assert checked[0]["status"] == "missing_identical_condition_screen"


def test_selection_skips_used_and_infeasible_before_first_feasible() -> None:
    evidence = {
        ("source-1", "reserve-2", "clean"): _evidence("reserve-2", "clean", False),
        ("source-1", "reserve-3", "clean"): _evidence("reserve-3", "clean", True),
    }
    selected, screen, blocker, checked = select_first_eligible_reserve(
        [
            _reserve("reserve-1", 1),
            _reserve("reserve-2", 2),
            _reserve("reserve-3", 3),
        ],
        source_instance="source-1",
        condition="clean",
        evidence=evidence,
        used_instances={"reserve-1"},
    )
    assert blocker is None
    assert selected is not None and selected["instance_id"] == "reserve-3"
    assert screen is evidence[("source-1", "reserve-3", "clean")]
    assert [row["status"] for row in checked] == [
        "skipped_already_used",
        "infeasible",
        "feasible",
    ]


def test_selection_reports_empty_frozen_stratum() -> None:
    selected, screen, blocker, checked = select_first_eligible_reserve(
        [],
        source_instance="source-1",
        condition="retrieval_degradation",
        evidence={},
        used_instances=set(),
    )
    assert selected is None
    assert screen is None
    assert blocker == "no_same_repository_difficulty_reserve"
    assert checked == []
