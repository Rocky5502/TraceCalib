from scripts.reconcile_t06_a04_exclusions import classify_candidates


def test_classification_is_invariant_to_forbidden_outcomes() -> None:
    candidates = [
        {"instance_id": "a", "final_eligibility": "frozen_screen_infeasible"},
        {"instance_id": "b", "final_eligibility": "reserved_or_consumed"},
    ]
    baseline = classify_candidates(candidates)
    contaminated = [
        row
        | {
            "resolved": index == 0,
            "harness_outcome": "PASS" if index == 0 else "FAIL",
            "patch_quality": 1.0 - index,
            "gold_patch": "forbidden",
            "hidden_tests": ["forbidden"],
            "rq_metrics": {"auc": 0.99},
        }
        for index, row in enumerate(candidates)
    ]
    assert baseline == "B"
    assert classify_candidates(contaminated) == baseline


def test_feasible_candidate_wins_without_outcome_fields() -> None:
    assert classify_candidates(
        [{"instance_id": "a", "final_eligibility": "eligible_feasible"}]
    ) == "A"


def test_empty_frozen_reserve_is_fail_closed_exhaustion() -> None:
    assert classify_candidates([]) == "B"


def test_unscreened_candidate_requires_human_governance() -> None:
    assert classify_candidates(
        [{"instance_id": "a", "final_eligibility": "unscreened_candidate"}]
    ) == "D"
