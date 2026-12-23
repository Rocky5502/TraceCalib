from scripts.prepare_amendment_02_screen_candidates import (
    replacement_run_id,
    validate_governed_groups,
)


def test_replacement_run_id_is_amendment_02_specific() -> None:
    value = replacement_run_id("source-run", "org__task-1")
    assert value == "source-run-amendment-02-replacement-org-task-1"


def test_validate_governed_groups_rejects_cross_repository_authorization() -> None:
    authorization = {
        "level_2": {"status": "APPROVED", "approved_assignments": []},
        "level_3_authorized": False,
        "level_4_authorized": False,
        "cross_repository_replacement_authorized": True,
    }
    ambiguity = {"status": "HUMAN_VALIDATED_FROZEN", "candidates": []}
    try:
        validate_governed_groups(authorization, ambiguity)
    except ValueError as exc:
        assert "cross-repository" in str(exc)
    else:
        raise AssertionError("Cross-repository authorization should be rejected")
