import hashlib

from scripts.screen_agentless_context_feasibility import (
    _apply_pending_ambiguity_for_technical_screen,
    amendment03_runtime_path_safe_from_lengths,
    deterministic_candidate_files,
    effective_input_limit,
    feasible_from_lengths,
    proposed_runtime_path_safe_from_lengths,
)


def test_effective_input_limit_reserves_output_and_safety() -> None:
    assert (
        effective_input_limit(
            context_tokens=32_768,
            safety_margin_tokens=2_048,
            output_reservation_tokens=1_024,
        )
        == 29_696
    )


def test_feasibility_is_strictly_below_frozen_cap() -> None:
    common = {
        "file_localization_tokens": 500,
        "max_compressed_related_tokens": 1_500,
        "max_full_file_localization_tokens": 11_999,
        "max_full_file_repair_tokens": 11_000,
        "min_compressed_related_tokens": 1_000,
        "min_full_file_localization_tokens": 11_000,
        "min_full_file_repair_tokens": 10_000,
        "min_joint_primary_context_tokens": 11_000,
        "probe_envelope_tokens": 4_000,
    }
    assert feasible_from_lengths(common) == (True, [])
    failed = common | {"min_joint_primary_context_tokens": 12_000}
    feasible, reasons = feasible_from_lengths(failed)
    assert not feasible
    assert reasons == ["min_joint_primary_context_tokens>=12000"]


def test_deterministic_candidates_prioritize_repeated_exact_path_mentions() -> None:
    files = ["src/a.py", "src/large.py", "src/z.py"]
    issue = "See src/a.py once; src/large.py fails and src/large.py needs care."
    assert deterministic_candidate_files(issue, files, 2) == [
        "src/large.py",
        "src/a.py",
    ]


def test_proposed_runtime_rule_catches_astropy_13977_false_positive() -> None:
    observed_screen_lengths = {
        "file_localization_tokens": 3723,
        "max_compressed_related_tokens": 3560,
        "max_full_file_localization_tokens": 26836,
        "max_full_file_repair_tokens": 19987,
        "min_compressed_related_tokens": 1373,
        "min_full_file_localization_tokens": 4477,
        "min_full_file_repair_tokens": 3806,
        "min_joint_primary_context_tokens": 4477,
        "probe_envelope_tokens": 4392,
    }
    assert feasible_from_lengths(observed_screen_lengths) == (True, [])
    safe, reasons = proposed_runtime_path_safe_from_lengths(observed_screen_lengths)
    assert not safe
    assert reasons == [
        "max_full_file_localization_tokens>=12000",
        "max_full_file_repair_tokens>=12000",
    ]


def test_amendment03_rule_catches_observed_runtime_path() -> None:
    lengths = {
        "file_localization_tokens": 3723,
        "max_all_selectable_single_file_localization_tokens": 20665,
        "max_all_selectable_single_file_repair_tokens": 19987,
        "probe_envelope_tokens": 4392,
    }
    feasible, reasons = amendment03_runtime_path_safe_from_lengths(lengths)
    assert not feasible
    assert reasons == [
        "max_all_selectable_single_file_localization_tokens>=12000",
        "max_all_selectable_single_file_repair_tokens>=12000",
    ]


def test_pending_ambiguity_can_only_be_hash_applied_for_screening() -> None:
    problem = "Observed behavior. Expected result should remain stable."
    removed = "Expected result should remain stable."
    start = problem.index(removed)
    transformed = problem[:start]
    manifest = {
        "tasks": [
            {
                "instance_id": "example__repo-1",
                "clean_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
                "ambiguous_specification": {
                    "removals": [
                        {
                            "remove_start": start,
                            "remove_end": start + len(removed),
                            "removed_text_sha256": hashlib.sha256(removed.encode()).hexdigest(),
                        }
                    ],
                    "transformed_problem_sha256": hashlib.sha256(transformed.encode()).hexdigest(),
                    "human_validation": {"status": "PENDING"},
                },
            }
        ]
    }
    row, metadata = _apply_pending_ambiguity_for_technical_screen(
        {"instance_id": "example__repo-1", "problem_statement": problem}, manifest
    )
    assert row["problem_statement"] == transformed
    assert metadata == {
        "technical_screen_only": True,
        "human_validation_status": "PENDING",
    }
