import json
from pathlib import Path

PROPOSAL = Path(
    "artifacts/protocol_amendments/"
    "swebench-core-v1.5-amendment-02-replacement-governance.json"
)


def load_proposal() -> dict:
    return json.loads(PROPOSAL.read_text(encoding="utf-8"))


def test_amendment_02_is_frozen_only_after_final_governance() -> None:
    proposal = load_proposal()

    assert proposal["status"] == "FROZEN"
    assert proposal["automatically_frozen"] is False
    assert proposal["freeze_eligible"] is True
    assert proposal["material_change"]["human_approval_required_before_freeze"]
    assert proposal["human_authorization"]["level_2"]["status"] == "APPROVED"
    assert proposal["human_authorization"]["level_3_authorized"] is False
    assert proposal["human_authorization"]["level_4_authorized"] is False
    assert proposal["prespecified_sensitivity_analysis"]["required"] is True
    assert proposal["human_ambiguity_approval_status"] == "HUMAN_VALIDATED_FROZEN"
    assert proposal["full_replacement_manifest_sha256"]
    retry = proposal["level_2_clean_retry"]
    assert retry["prior_infeasible_candidate"] == "pydata__xarray-6744"
    assert retry["prior_min_joint_primary_context_tokens"] == 12_105
    assert retry["selected_candidate"] == "pydata__xarray-3677"
    assert retry["selected_min_joint_primary_context_tokens"] == 9_604
    assert retry["primary_input_limit_tokens"] == 12_000
    assert retry["screen_order"] == 1
    assert not retry["level_3_used"]
    assert not retry["level_4_used"]
    assert not retry["cross_repository_used"]


def test_amendment_02_accounts_for_all_18_gap_cells_without_outcomes() -> None:
    proposal = load_proposal()
    scope = proposal["scope"]
    checks = proposal["balance_and_leakage_checks"]

    assert scope["governance_gap_cell_count"] == 18
    assert scope["proposed_assignment_cell_count"] == 12
    assert scope["blocked_ambiguity_cell_count"] == 6
    assert checks["repository_changes"] == 0
    assert checks["partition_changes"] == 0
    assert checks["condition_changes"] == 0
    assert checks["model_changes"] == 0
    assert checks["agent_changes"] == 0
    assert checks["seed_changes"] == 0
    assert checks["no_duplicate_reserve_reuse"] is True
    assert checks["sealed_outcome_information_used"] is False
    assert proposal["outcome_independence"]["forbidden_inputs_loaded"] is False
    assert all(row["replacement_indicator"] for row in proposal["proposed_assignments"])
    assert all(
        row["original_difficulty_band"] == "1-4 hours"
        and row["replacement_difficulty_band"] == "15 min - 1 hour"
        for row in proposal["proposed_assignments"]
    )


def test_amendment_02_preserves_initial_ambiguity_gate_and_final_human_lock() -> None:
    proposal = load_proposal()
    blockers = proposal["blocked_ambiguity_groups"]

    assert sum(row["affected_cell_count"] for row in blockers) == 6
    assert all(
        row["candidate_construction_authorized_for_human_review"]
        for row in blockers
    )
    assert all(not row["model_inference_authorized"] for row in blockers)
    assert all(
        not row["same_repository_candidates_with_approved_variant"]
        for row in blockers
    )
    assert proposal["initial_proposed_assignments_preserved"] is True
    assert proposal["human_ambiguity_approval_status"] == "HUMAN_VALIDATED_FROZEN"
    final_groups = proposal["final_governed_assignments"]
    assert len(final_groups) == 20
    assert sum(row["cell_count"] for row in final_groups) == 72


def test_amendment_02_report_matches_current_authorization() -> None:
    report = Path("reports/PROTOCOL_AMENDMENT_02.md").read_text(encoding="utf-8")

    assert "Status: **FROZEN**" in report
    assert "`pydata__xarray-6744` was infeasible at 12,105 tokens" in report
    assert "`pydata__xarray-3677` at rank 1" in report
    assert "Cross-repository, Level-3, and Level-4 replacements: **0**" in report
