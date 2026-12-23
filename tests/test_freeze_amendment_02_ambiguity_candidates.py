from scripts.freeze_amendment_02_ambiguity_candidates import validate_candidate
from scripts.generate_amendment_02_ambiguity_review import transform, unified_diff
from tracecalib.pilot.conditions import sha256_text


def _candidate() -> dict[str, object]:
    original = "title\nremove this\nkeep this\n"
    transformed = transform(original, [(6, 18)])
    return {
        "candidate_id": "AMEND02-AMB-TEST",
        "reserve_original_issue_text": original,
        "proposed_ambiguity_transformed_issue_text": transformed,
        "clean_reserve_issue_sha256": sha256_text(original),
        "candidate_sha256": sha256_text(transformed),
        "exact_textual_diff": unified_diff(original, transformed),
        "gold_information_introduced": False,
        "forbidden_fields_loaded": False,
    }


def test_validate_candidate_accepts_hash_identical_text_and_diff() -> None:
    validate_candidate(_candidate())


def test_validate_candidate_rejects_text_mutation() -> None:
    candidate = _candidate()
    candidate["proposed_ambiguity_transformed_issue_text"] = "changed"
    try:
        validate_candidate(candidate)
    except ValueError as exc:
        assert "Transformed issue hash mismatch" in str(exc)
    else:
        raise AssertionError("Text mutation should have been rejected")
