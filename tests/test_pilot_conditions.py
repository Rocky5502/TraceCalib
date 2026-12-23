import pytest

from tracecalib.pilot.conditions import apply_condition, retrieval_parameters, sha256_text


def _manifest(status: str = "PENDING", reviewer: str | None = None) -> dict:
    original = "Fix the parser.\nIt should return one item for an empty marker.\n"
    removed = "It should return one item for an empty marker.\n"
    transformed = original.replace(removed, "")
    return {
        "schema_version": 1,
        "tasks": [
            {
                "instance_id": "repo__issue-1",
                "clean_problem_sha256": sha256_text(original),
                "ambiguous_specification": {
                    "method": "remove_acceptance_line",
                    "remove_start": original.index(removed),
                    "remove_end": original.index(removed) + len(removed),
                    "removed_text_sha256": sha256_text(removed),
                    "transformed_problem_sha256": sha256_text(transformed),
                    "human_validation": {"status": status, "reviewer": reviewer},
                },
                "retrieval_degradation": {
                    "method": "reduce_search_budget_without_gold_file_filtering",
                    "agent_parameters": {"mini_swe_agent": {"step_limit": 8}},
                    "uses_gold_changed_files": False,
                },
            }
        ],
    }


def _instance() -> dict:
    return {
        "instance_id": "repo__issue-1",
        "problem_statement": "Fix the parser.\nIt should return one item for an empty marker.\n",
    }


def test_ambiguity_condition_refuses_unreviewed_candidate() -> None:
    with pytest.raises(ValueError, match="lacks human approval"):
        apply_condition(_instance(), "ambiguous_specification", _manifest())


def test_ambiguity_condition_applies_only_hash_verified_approved_span() -> None:
    conditioned, metadata = apply_condition(
        _instance(), "ambiguous_specification", _manifest("APPROVED", "human-1")
    )
    assert conditioned["problem_statement"] == "Fix the parser.\n"
    assert metadata["human_reviewer"] == "human-1"


def test_retrieval_degradation_uses_resource_limits_not_gold_files() -> None:
    conditioned, metadata = apply_condition(_instance(), "retrieval_degradation", _manifest())
    assert conditioned == _instance()
    assert retrieval_parameters(metadata, "mini_swe_agent") == {"step_limit": 8}


def test_approved_ambiguity_applies_multiple_hash_verified_removals() -> None:
    original = "keep A remove-one keep B remove-two keep C"
    removed_texts = ["remove-one ", "remove-two "]
    manifest = _manifest("APPROVED", "human-1")
    entry = manifest["tasks"][0]
    entry["clean_problem_sha256"] = sha256_text(original)
    ambiguity = entry["ambiguous_specification"]
    ambiguity.pop("remove_start")
    ambiguity.pop("remove_end")
    ambiguity.pop("removed_text_sha256")
    ambiguity["removals"] = [
        {
            "remove_start": original.index(removed),
            "remove_end": original.index(removed) + len(removed),
            "removed_text_sha256": sha256_text(removed),
        }
        for removed in removed_texts
    ]
    transformed = original
    for removed in removed_texts:
        transformed = transformed.replace(removed, "")
    ambiguity["transformed_problem_sha256"] = sha256_text(transformed)

    conditioned, _ = apply_condition(
        {"instance_id": "repo__issue-1", "problem_statement": original},
        "ambiguous_specification",
        manifest,
    )

    assert conditioned["problem_statement"] == transformed


def test_reviewed_specification_edit_checks_replacement_bytes() -> None:
    manifest = _manifest("APPROVED", "human-1")
    ambiguity = manifest["tasks"][0]["ambiguous_specification"]
    original = _instance()["problem_statement"]
    replacement = "Keep empty-marker handling consistent.\n"
    ambiguity["method"] = "reviewed_specification_edit"
    ambiguity["removals"] = [
        {
            "remove_start": len(original),
            "remove_end": len(original),
            "removed_text_sha256": sha256_text(""),
            "replacement_text": replacement,
            "replacement_text_sha256": sha256_text(replacement),
        }
    ]
    ambiguity["transformed_problem_sha256"] = sha256_text(original + replacement)
    conditioned, _ = apply_condition(_instance(), "ambiguous_specification", manifest)
    assert conditioned["problem_statement"] == original + replacement
    ambiguity["removals"][0]["replacement_text"] = "Different text"
    with pytest.raises(ValueError, match="replacement hash mismatch"):
        apply_condition(_instance(), "ambiguous_specification", manifest)
