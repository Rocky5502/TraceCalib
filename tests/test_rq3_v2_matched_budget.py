from scripts.analyze_rq3_v2_matched_budget import Arm, compare, resource_vector, strict_grade


def test_scored_outcome_survives_missing_wall_time_without_entering_cost_match():
    measured = resource_vector({
        "input_tokens": 10, "output_tokens": 2, "tests": 0,
        "wall_seconds": 2, "provider_cost_usd": 0.0,
    })
    incomplete = measured | {"wall_seconds": None}
    weights = dict.fromkeys(measured, 1.0)
    panels = {
        1: {"stage": Arm(False, True, measured), "control": Arm(False, True, measured)},
        2: {"stage": Arm(True, True, measured), "control": Arm(False, True, measured)},
        3: {"stage": Arm(False, True, measured), "control": Arm(False, True, measured)},
        4: {"stage": Arm(True, True, measured), "control": Arm(False, True, incomplete)},
    }
    result = compare(
        panels, "stage", "control", {1: "a", 2: "b", 3: "c", 4: "a"},
        weights, strict=True, tolerance=0.05,
    )
    assert result["outcome_pair_positions"] == [1, 2, 3, 4]
    assert result["cost_pair_positions"] == [1, 2, 3]
    assert result["success_difference"]["task_weighted"] == 0.5
    assert result["budget_matched"] is True
    assert result["repository_sign_flip"] == {"p": 1.0, "assignments": 8}
    assert result["reference_mean_components"]["provider_cost_usd"] == 0.0


def test_equal_completion_caps_do_not_make_costs_match_and_strict_pairs_need_both_arms():
    low = resource_vector({
        "input_tokens": 10, "output_tokens": 2, "tests": 0,
        "wall_seconds": 2, "provider_cost_usd": 0.0,
    })
    high = low | {"input_tokens": 20}
    panels = {
        1: {("stage", 512): Arm(False, True, low), ("control", 512): Arm(False, True, high)},
        2: {("stage", 512): Arm(False, True, low), ("control", 512): Arm(False, False, low)},
    }
    result = compare(
        panels, ("stage", 512), ("control", 512), {1: "a", 2: "b"},
        dict.fromkeys(low, 1.0), strict=True, tolerance=0.05,
    )
    assert result["cost_pair_positions"] == [1]
    assert result["cost_delta"]["task_weighted"] == -10
    assert result["budget_matched"] is False
    assert result["repository_sign_flip"] is None
    assert strict_grade({"required_tests": 8, "parsed_tests": 8})
    assert not strict_grade({"required_tests": 8, "parsed_tests": 7})
    assert not strict_grade({
        "required_tests": 8, "parsed_tests": 8, "strict_census_eligible": False,
    })
