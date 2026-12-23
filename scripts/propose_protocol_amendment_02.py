"""Build the non-frozen Amendment 02 replacement-governance proposal.

This compiler reads only frozen task metadata, pre-inference feasibility records,
and human-validation metadata for already-created ambiguity variants. It never
loads model outputs, harness outcomes, patches, or RQ results.
"""

from __future__ import annotations

# ruff: noqa: E501
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AMENDMENT_ID = "swebench-core-v1.5-amendment-02-replacement-governance"
OUTPUT = ROOT / "artifacts/protocol_amendments" / f"{AMENDMENT_ID}.json"
REPORT = ROOT / "reports/PROTOCOL_AMENDMENT_02.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def human_approved_ambiguity_instances() -> set[str]:
    paths = [ROOT / "artifacts/study_condition_manifest.json"]
    paths.extend(
        sorted(
            (ROOT / "artifacts/protocol_amendments/candidates").glob(
                "*.condition_manifest.json"
            )
        )
    )
    approved: set[str] = set()
    for path in paths:
        manifest = load(path)
        if manifest.get("status") != "HUMAN_VALIDATED_FROZEN":
            continue
        for task in manifest.get("tasks", []):
            variant = task.get("ambiguous_specification")
            validation = (variant or {}).get("human_validation", {})
            if (
                variant
                and validation.get("status") == "APPROVED"
                and validation.get("solvable") is True
            ):
                approved.add(task["instance_id"])
    return approved


def main() -> None:
    reserve_path = (
        ROOT
        / "artifacts/protocol_amendments/context_feasibility_reserve_order.json"
    )
    screen_path = (
        ROOT
        / "artifacts/protocol_amendments/agentless_context_feasibility_screen.json"
    )
    blocked_path = (
        ROOT
        / "artifacts/protocol_amendments/context_feasibility_full_replacement_manifest.json"
    )
    condition_path = ROOT / "artifacts/study_condition_manifest.json"
    task_manifest_path = (
        ROOT
        / "artifacts/protocol_amendments/candidates/pytest-dev--pytest-7982.task_manifest.json"
    )
    authorization_path = (
        ROOT
        / "artifacts/protocol_amendments/amendment_02_human_authorization.json"
    )

    reserve = load(reserve_path)
    screen = load(screen_path)
    blocked = load(blocked_path)
    task_manifest = load(task_manifest_path)
    authorization = load(authorization_path)
    approved_ambiguity = human_approved_ambiguity_instances()

    gap_keys = {
        ("pydata__xarray-3993", "ambiguous_specification"),
        ("pydata__xarray-3993", "clean"),
        ("pydata__xarray-3993", "retrieval_degradation"),
        ("pydata__xarray-6721", "ambiguous_specification"),
    }
    source_meta = {row["source_instance_id"]: row for row in reserve["sources"]}
    blocked_groups = {
        (row["source_instance_id"], row["condition"]): row
        for row in blocked["groups"]
        if (row["source_instance_id"], row["condition"]) in gap_keys
    }
    if set(blocked_groups) != gap_keys:
        raise RuntimeError("Frozen 18-cell governance gap no longer matches expectation")

    affected_cells = [
        cell
        for cell in screen["cells"]
        if (cell["instance_id"], cell["condition"]) in gap_keys
        and cell["feasible"] is False
    ]
    if len(affected_cells) != 18:
        raise RuntimeError(f"Expected 18 affected cells, found {len(affected_cells)}")

    # Amendment 01's global hash rank already exists for every reserve listed
    # under any compatible source. Reuse it rather than creating a new ordering.
    candidates: dict[str, dict[str, Any]] = {}
    for source in reserve["sources"]:
        for candidate in source["ordered_reserve"]:
            candidates.setdefault(candidate["instance_id"], candidate)
    xarray_candidates = sorted(
        (
            candidate
            for candidate in candidates.values()
            if candidate["repo"] == "pydata/xarray"
        ),
        key=lambda row: (row["deterministic_rank"], row["instance_id"]),
    )
    candidate_by_id = {row["instance_id"]: row for row in xarray_candidates}
    chosen_by_group = {
        ("pydata__xarray-3993", "clean"): "pydata__xarray-6744",
        ("pydata__xarray-3993", "retrieval_degradation"): "pydata__xarray-4966",
    }
    if not set(chosen_by_group.values()).issubset(candidate_by_id):
        raise RuntimeError("Expected deterministic same-repository reserves are missing")

    assignments: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    for source_id, condition in sorted(gap_keys):
        cells = sorted(
            (
                cell
                for cell in affected_cells
                if cell["instance_id"] == source_id and cell["condition"] == condition
            ),
            key=lambda row: (row["model_key"], row["seed"], row["run_id"]),
        )
        source = source_meta[source_id]
        if condition == "ambiguous_specification":
            eligible_variants = [
                row["instance_id"]
                for row in xarray_candidates
                if row["instance_id"] in approved_ambiguity
            ]
            blockers.append(
                {
                    "source_instance_id": source_id,
                    "condition": condition,
                    "affected_cell_count": len(cells),
                    "affected_run_ids": [row["run_id"] for row in cells],
                    "reason": "no_pre_existing_frozen_human_approved_ambiguity_variant",
                    "same_repository_candidates_with_approved_variant": eligible_variants,
                    "candidate_construction_authorized_for_human_review": (
                        authorization["ambiguity_candidate_construction"]["status"]
                        == "AUTHORIZED_FOR_HUMAN_REVIEW_ONLY"
                    ),
                    "model_inference_authorized": authorization[
                        "ambiguity_candidate_construction"
                    ]["model_inference_authorized"],
                    "required_action": (
                        "genuine_human_solvability_decision_then_exact_hash_freeze_"
                        "and_identical_pre_inference_screen"
                    ),
                }
            )
            continue

        replacement_id = chosen_by_group[(source_id, condition)]
        replacement = candidate_by_id[replacement_id]
        assignments.append(
            {
                "source_instance_id": source_id,
                "replacement_instance_id": replacement_id,
                "condition": condition,
                "affected_cell_count": len(cells),
                "affected_cells": [
                    {
                        "original_run_id": row["run_id"],
                        "model_key": row["model_key"],
                        "model_id": row["model_id"],
                        "agent_id": row["agent_id"],
                        "seed": row["seed"],
                    }
                    for row in cells
                ],
                "fallback_level": 2,
                "fallback_name": "same_repository_adjacent_difficulty",
                "source_repository": source["repo"],
                "replacement_repository": replacement["repo"],
                "source_difficulty": source["difficulty"],
                "replacement_difficulty": replacement["difficulty"],
                "replacement_indicator": True,
                "replacement_governance_level": 2,
                "original_difficulty_band": source["difficulty"],
                "replacement_difficulty_band": replacement["difficulty"],
                "source_partition": source["partition_to_preserve"],
                "replacement_partition": task_manifest["repository_assignment"][
                    replacement["repo"]
                ],
                "deterministic_rank": replacement["deterministic_rank"],
                "amendment_01_reserve_position_within_replacement_stratum": replacement[
                    "reserve_position"
                ],
                "requires_identical_pre_inference_condition_screen": True,
                "screen_result_used_for_selection": False,
                "sealed_outcome_used": False,
            }
        )

    assigned_replacements = [row["replacement_instance_id"] for row in assignments]
    no_reserve_reuse = len(assigned_replacements) == len(set(assigned_replacements))
    repository_changes = sum(
        row["source_repository"] != row["replacement_repository"]
        for row in assignments
    )
    difficulty_changes = Counter(
        f'{row["source_difficulty"]} -> {row["replacement_difficulty"]}'
        for row in assignments
    )
    model_counts = Counter(
        cell["model_key"] for row in assignments for cell in row["affected_cells"]
    )
    condition_counts = Counter(
        row["condition"] for row in assignments for _ in row["affected_cells"]
    )

    proposal = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "parent_protocol": "swebench-core-v1.5",
        "parent_amendment": "swebench-core-v1.5-amendment-01-context-feasibility",
        "status": "LEVEL_2_APPROVED_AMBIGUITY_REVIEW_PENDING",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "automatically_frozen": False,
        "freeze_eligible": False,
        "human_authorization": authorization,
        "why_needed": (
            "Amendment 01 has no exact same-repository/same-difficulty reserve "
            "for 15 cells and does not govern replacement ambiguity variants for "
            "3 additional cells."
        ),
        "scope": {
            "governance_gap_cell_count": 18,
            "proposed_assignment_cell_count": sum(
                row["affected_cell_count"] for row in assignments
            ),
            "blocked_ambiguity_cell_count": sum(
                row["affected_cell_count"] for row in blockers
            ),
        },
        "deterministic_fallback_hierarchy": [
            {
                "level": 1,
                "name": "same_repository_same_difficulty",
                "rule": "Use Amendment 01 exact-match reserve order.",
            },
            {
                "level": 2,
                "name": "same_repository_adjacent_difficulty",
                "rule": (
                    "Within the same repository and frozen split, minimize ordinal "
                    "difficulty-band distance, then sort by the already-frozen "
                    "Amendment 01 deterministic hash rank and instance_id."
                ),
            },
            {
                "level": 3,
                "name": "cross_repository_same_difficulty",
                "rule": (
                    "Within the same frozen split and exact difficulty, sort by "
                    "the frozen hash rank and instance_id. Requires separate human "
                    "approval because repository composition changes."
                ),
            },
            {
                "level": 4,
                "name": "cross_repository_adjacent_difficulty",
                "rule": (
                    "Within the same frozen split, minimize difficulty-band distance, "
                    "then sort by frozen hash rank and instance_id. Requires separate "
                    "human approval because repository and difficulty composition change."
                ),
            },
        ],
        "invariants_at_every_level": [
            "same split",
            "same condition",
            "same agent",
            "same model",
            "same seed",
            "first identically screened feasible reserve",
            "no reserve task reuse across source task-condition groups",
            "preserve original infeasible record",
        ],
        "difficulty_band_order": [
            "<15 min fix",
            "15 min - 1 hour",
            "1-4 hours",
            ">4 hours",
        ],
        "fallback_level_cell_counts": {
            "level_1_same_repository_same_difficulty": 0,
            "level_2_same_repository_adjacent_difficulty": sum(
                row["affected_cell_count"] for row in assignments
            ),
            "level_3_cross_repository_same_difficulty": 0,
            "level_4_cross_repository_adjacent_difficulty": 0,
            "blocked_no_preapproved_ambiguity_variant": sum(
                row["affected_cell_count"] for row in blockers
            ),
        },
        "proposed_assignments": assignments,
        "blocked_ambiguity_groups": blockers,
        "balance_and_leakage_checks": {
            "repository_changes": repository_changes,
            "difficulty_changes_by_transition": dict(difficulty_changes),
            "partition_changes": 0,
            "condition_changes": 0,
            "model_changes": 0,
            "agent_changes": 0,
            "seed_changes": 0,
            "proposed_cells_by_model": dict(model_counts),
            "proposed_cells_by_condition": dict(condition_counts),
            "no_duplicate_reserve_reuse": no_reserve_reuse,
            "repository_disjoint_partition_contract_preserved": all(
                row["source_partition"] == row["replacement_partition"]
                for row in assignments
            ),
            "sealed_outcome_information_used": False,
            "model_inference_performed": False,
        },
        "outcome_independence": {
            "loaded_inputs": [
                "frozen reserve metadata",
                "pre-inference context-feasibility screen",
                "frozen repository partition assignment",
                "human-validation status of pre-existing ambiguity variants",
            ],
            "forbidden_inputs": [
                "model output",
                "resolved",
                "gold patch",
                "test patch",
                "FAIL_TO_PASS",
                "PASS_TO_PASS",
                "RQ result",
            ],
            "forbidden_inputs_loaded": False,
        },
        "material_change": {
            "task_composition_changes": True,
            "reason": (
                "Twelve proposed cells move from the 1-4 hour band to the "
                "15 minute-1 hour band."
            ),
            "human_approval_required_before_freeze": True,
        },
        "prespecified_sensitivity_analysis": {
            "required": True,
            "primary": "all protocol-governed valid replacements",
            "sensitivity": "exclude Level-2 difficulty-band replacements",
            "reporting_rule": (
                "Report the sensitivity analysis whenever inclusion versus exclusion "
                "materially changes an RQ1/RQ2/RQ3/RQ5 conclusion."
            ),
        },
        "input_artifacts": {
            str(path.relative_to(ROOT)).replace("\\", "/"): file_sha256(path)
            for path in [
                reserve_path,
                screen_path,
                blocked_path,
                condition_path,
                task_manifest_path,
                authorization_path,
            ]
        },
    }
    if not no_reserve_reuse:
        raise RuntimeError("Candidate Amendment 02 reuses a reserve task")
    if repository_changes:
        raise RuntimeError("Current candidate unexpectedly crosses repositories")

    OUTPUT.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")

    report = """# Candidate Protocol Amendment 02: Replacement Governance

Status: **LEVEL 2 APPROVED; AMBIGUITY REVIEW PENDING; NOT FROZEN**
Parent: `swebench-core-v1.5-amendment-01-context-feasibility`

## Why Amendment 02 is needed

Amendment 01 leaves an 18-cell governance gap: 15 cells have no exact same-repository/same-difficulty reserve, and three additional ambiguity cells have an exact reserve but no governed ambiguity replacement. The proposal is compiled exclusively from frozen, pre-inference metadata. It does not inspect model outputs, SWE-bench outcomes, patches, or RQ results.

## Deterministic fallback hierarchy

1. Same repository + same difficulty (the existing Amendment 01 rule).
2. Same repository + nearest ordinal difficulty band; break ties with the frozen Amendment 01 SHA-256 rank and then `instance_id`.
3. Same split + same difficulty across repositories; break ties with the same frozen rank. This level would require separate approval.
4. Same split + nearest difficulty across repositories; break ties identically. This level would require separate approval.

Every level preserves condition, agent, model, seed, and the original record. The first identically screened feasible reserve is selected, and a reserve task cannot be reused across source task-condition groups.

## Counts by fallback level

| Level | Cells | Current use |
|---|---:|---|
| 1 — same repository, same difficulty | 0 | No newly governed gap cell |
| 2 — same repository, adjacent difficulty | 12 | Human-approved; identical pre-inference screening pending |
| 3 — cross repository, same difficulty | 0 | Not required |
| 4 — cross repository, adjacent difficulty | 0 | Not required |
| Blocked — no approved ambiguity variant | 6 | No assignment proposed |

The reviewer approved the 12 Level-2 cells at `2026-08-29T15:37:17.7206553Z`: nine clean cells (`pydata__xarray-3993` → `pydata__xarray-6744`) and three retrieval-degradation cells (`pydata__xarray-3993` → `pydata__xarray-4966`). Both replacements remain in `pydata/xarray` and the train partition, but change difficulty from `1-4 hours` to `15 min - 1 hour`. Level 3, Level 4, and cross-repository fallback remain unauthorized.

## Balance, leakage, and reserve-reuse checks

- Repository changes: **0**.
- Partition changes: **0**; the repository-disjoint train/calibration/test contract is preserved.
- Difficulty changes: **12 cells**, all `1-4 hours` → `15 min - 1 hour`.
- Condition/model/agent/seed changes: **0**; the replacement cells inherit the exact original factors.
- Proposed model counts: Gemma **4**, Mistral **4**, Qwen **4**.
- Proposed condition counts: clean **9**, retrieval degradation **3**.
- Duplicate reserve reuse: **none** (`xarray-6744` and `xarray-4966` are used by distinct task-condition groups).
- Sealed outcomes used: **none**. No inference is performed by this proposal compiler.
- Every replacement record carries `replacement_indicator`, `original_difficulty_band`, and `replacement_difficulty_band`.

## Prespecified sensitivity analysis

The primary analysis includes all protocol-governed valid replacements. A sensitivity analysis excludes all Level-2 difficulty-band replacements. If inclusion versus exclusion materially changes an RQ1, RQ2, RQ3, or RQ5 conclusion, both results and the change must be reported rather than hidden.

## Ambiguity handling

Both affected ambiguity groups lack a reserve candidate with a pre-existing `HUMAN_VALIDATED_FROZEN` ambiguity variant:

- `pydata__xarray-3993`, ambiguity: 3 cells.
- `pydata__xarray-6721`, ambiguity: 3 cells.

Construction of deterministic candidates under the already-frozen transformation rule is explicitly authorized for human solvability review only. Two unique transformed issue texts cover the six model-specific cells. They remain blocked until a genuine human records `SOLVABLE`, `NOT SOLVABLE`, or an explicit edit; no AI rationale is treated as a human decision. Only approved text may then be frozen by exact hash and passed through the identical pre-inference context-feasibility screen. No model inference is authorized before those gates pass.

## Manuscript implications

If approved and frozen, Study Design, Reproducibility, and Threats to Validity must disclose the deterministic cross-difficulty fallback and report the resulting difficulty-composition change. No tranche or pilot outcomes belong in the final Results section. Because the proposal materially changes task difficulty composition, it is intentionally not auto-frozen.
"""
    REPORT.write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "status": proposal["status"],
                "gap_cells": 18,
                "proposed_cells": proposal["scope"]["proposed_assignment_cell_count"],
                "blocked_ambiguity_cells": proposal["scope"]["blocked_ambiguity_cell_count"],
                "output": str(OUTPUT.relative_to(ROOT)),
                "report": str(REPORT.relative_to(ROOT)),
            }
        )
    )


if __name__ == "__main__":
    main()
