"""Generate Amendment 02 ambiguity candidates for human review only.

The generator uses the already-frozen ambiguity transformation implementation,
frozen reserve ranks, and dataset issue text. It deliberately does not load gold
patches, tests, model outputs, harness outcomes, or RQ results and cannot approve
or freeze a candidate.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

try:
    from scripts.prepare_condition_manifest import _curated_candidate
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from prepare_condition_manifest import _curated_candidate

from tracecalib.pilot.conditions import sha256_text

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_OUT = (
    ROOT
    / "artifacts/protocol_amendments/amendment_02_ambiguity_candidates.json"
)
PRIVATE_OUT = (
    ROOT
    / "artifacts/private/protocol_amendments/"
    "amendment_02_ambiguity_review_packet.json"
)
PRIVATE_REPORT = (
    ROOT
    / "artifacts/private/protocol_amendments/"
    "AMENDMENT_02_AMBIGUITY_REVIEW.md"
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(problem: str, spans: list[tuple[int, int]]) -> str:
    transformed = problem
    for start, end in reversed(spans):
        transformed = transformed[:start] + transformed[end:]
    return transformed


def unified_diff(original: str, transformed: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            transformed.splitlines(keepends=True),
            fromfile="reserve_original_issue",
            tofile="ambiguity_candidate_issue",
        )
    )


def main() -> None:
    dataset_path = (
        ROOT / "data/raw/swebench_verified/data/test-00000-of-00001.parquet"
    )
    reserve_path = (
        ROOT
        / "artifacts/protocol_amendments/context_feasibility_reserve_order.json"
    )
    screen_path = (
        ROOT
        / "artifacts/protocol_amendments/agentless_context_feasibility_screen.json"
    )
    authorization_path = (
        ROOT
        / "artifacts/protocol_amendments/amendment_02_human_authorization.json"
    )
    transformation_path = ROOT / "scripts/prepare_condition_manifest.py"

    reserve = load(reserve_path)
    screen = load(screen_path)
    authorization = load(authorization_path)
    used_reserves = {
        row["replacement_instance_id"]
        for row in authorization["level_2"]["approved_assignments"]
    }
    source_meta = {row["source_instance_id"]: row for row in reserve["sources"]}
    candidate_meta: dict[str, dict[str, Any]] = {}
    for source in reserve["sources"]:
        for candidate in source["ordered_reserve"]:
            candidate_meta.setdefault(candidate["instance_id"], candidate)
    xarray_candidates = sorted(
        (
            row
            for row in candidate_meta.values()
            if row["repo"] == "pydata/xarray"
            and row["difficulty"] == "15 min - 1 hour"
        ),
        key=lambda row: (row["deterministic_rank"], row["instance_id"]),
    )

    groups = [
        ("pydata__xarray-3993", 2, "same_repository_adjacent_difficulty"),
        ("pydata__xarray-6721", 1, "same_repository_same_difficulty"),
    ]
    selected: list[tuple[str, dict[str, Any], int, str]] = []
    for source_id, level, level_name in groups:
        candidate = next(
            row
            for row in xarray_candidates
            if row["instance_id"] not in used_reserves
        )
        used_reserves.add(candidate["instance_id"])
        selected.append((source_id, candidate, level, level_name))
    expected = ["pydata__xarray-6599", "pydata__xarray-6938"]
    if [row[1]["instance_id"] for row in selected] != expected:
        raise RuntimeError("Frozen reserve ranking changed for ambiguity candidates")

    required_ids = {
        *(source_id for source_id, _, _, _ in selected),
        *(candidate["instance_id"] for _, candidate, _, _ in selected),
    }
    rows = {
        row["instance_id"]: row
        for row in parquet.read_table(
            dataset_path,
            columns=["instance_id", "repo", "base_commit", "problem_statement"],
        ).to_pylist()
        if row["instance_id"] in required_ids
    }
    if set(rows) != required_ids:
        raise RuntimeError("Ambiguity review tasks are missing from the frozen dataset")

    generated_at = datetime.now(UTC).isoformat()
    public_candidates: list[dict[str, Any]] = []
    private_candidates: list[dict[str, Any]] = []
    for source_id, candidate, level, level_name in selected:
        reserve_id = candidate["instance_id"]
        source_problem = str(rows[source_id]["problem_statement"])
        reserve_problem = str(rows[reserve_id]["problem_statement"])
        spans, method, rationale = _curated_candidate(reserve_id, reserve_problem)
        transformed = transform(reserve_problem, spans)
        affected = sorted(
            (
                cell
                for cell in screen["cells"]
                if cell["instance_id"] == source_id
                and cell["condition"] == "ambiguous_specification"
                and cell["feasible"] is False
            ),
            key=lambda row: (row["model_key"], row["seed"], row["run_id"]),
        )
        if len(affected) != 3:
            raise RuntimeError(f"Expected three ambiguity cells for {source_id}")
        source = source_meta[source_id]
        removed = [reserve_problem[start:end] for start, end in spans]
        issue_token_upper_estimate = math.ceil(len(transformed.encode("utf-8")) / 3)
        if reserve_id == "pydata__xarray-6599":
            solvability_rationale = (
                "The title, expected stable/latest equality, complete executable example, "
                "contrasting correct and incorrect outputs, and environment remain. The "
                "removed narrative contains version-regression context, so this is the "
                "more aggressive candidate and merits careful human review."
            )
            question_flag = (
                "QUESTIONABLE: removal deletes the full What happened narrative, although "
                "the expected behavior, reproducer, and observed outputs remain."
            )
        else:
            solvability_rationale = (
                "The title, observed mutation description, executable reproducer, and output "
                "commentary remain; only the one-line expected non-mutation behavior is removed."
            )
            question_flag = "none"

        common = {
            "candidate_id": f"AMEND02-AMB-{len(public_candidates) + 1:02d}",
            "original_instance_id": source_id,
            "proposed_reserve_instance_id": reserve_id,
            "repository": candidate["repo"],
            "original_difficulty_band": source["difficulty"],
            "replacement_difficulty_band": candidate["difficulty"],
            "replacement_indicator": True,
            "replacement_governance_level": level,
            "replacement_governance_name": level_name,
            "condition": "ambiguous_specification",
            "reserve_deterministic_rank": candidate["deterministic_rank"],
            "perturbation_type": method,
            "withheld_or_blurred": removed,
            "solvability_rationale_ai_only": solvability_rationale,
            "questionable_flag": question_flag,
            "gold_information_introduced": False,
            "loaded_dataset_columns": [
                "instance_id",
                "repo",
                "base_commit",
                "problem_statement",
            ],
            "forbidden_fields_loaded": False,
            "candidate_sha256": sha256_text(transformed),
            "clean_reserve_issue_sha256": sha256_text(reserve_problem),
            "estimated_context_feasibility": {
                "status": "PENDING_EXACT_MODEL_FREE_SCREEN",
                "transformed_issue_utf8_bytes": len(transformed.encode("utf-8")),
                "conservative_issue_token_upper_estimate": issue_token_upper_estimate,
                "frozen_primary_input_limit_tokens": 12000,
                "issue_text_component_under_limit": issue_token_upper_estimate < 12000,
                "note": (
                    "This is an issue-text-only upper estimate. Exact feasibility also "
                    "depends on the frozen repository structure and ranked file context."
                ),
            },
            "proposed_replacement_relationship": {
                "source_task_condition": f"{source_id}:ambiguous_specification",
                "replacement_task_condition": f"{reserve_id}:ambiguous_specification",
                "affected_cell_count": len(affected),
                "affected_cells": [
                    {
                        "original_run_id": cell["run_id"],
                        "model_key": cell["model_key"],
                        "agent_id": cell["agent_id"],
                        "seed": cell["seed"],
                    }
                    for cell in affected
                ],
            },
            "human_validation": {
                "status": "PENDING",
                "reviewer": None,
                "reviewed_at_utc": None,
                "solvable": None,
                "notes": None,
            },
        }
        public_candidates.append(common)
        private_candidates.append(
            {
                **common,
                "source_original_issue_text": source_problem,
                "reserve_original_issue_text": reserve_problem,
                "proposed_ambiguity_transformed_issue_text": transformed,
                "exact_textual_diff": unified_diff(reserve_problem, transformed),
                "transformation_spans": [
                    {
                        "remove_start": start,
                        "remove_end": end,
                        "removed_text_sha256": sha256_text(reserve_problem[start:end]),
                    }
                    for start, end in spans
                ],
                "transformation_rationale": rationale,
            }
        )

    public_payload = {
        "schema_version": 1,
        "amendment_id": "swebench-core-v1.5-amendment-02-replacement-governance",
        "status": "HUMAN_SOLVABILITY_REVIEW_PENDING",
        "generated_at_utc": generated_at,
        "unique_candidate_variant_count": len(public_candidates),
        "affected_cell_count": sum(
            row["proposed_replacement_relationship"]["affected_cell_count"]
            for row in public_candidates
        ),
        "human_review_unit": (
            "one review per unique transformed issue text; each approved text governs "
            "three model-specific cells"
        ),
        "model_inference_performed": False,
        "candidates": public_candidates,
        "input_hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
            for path in [
                dataset_path,
                reserve_path,
                screen_path,
                authorization_path,
                transformation_path,
            ]
        },
    }
    private_payload = {
        **public_payload,
        "candidates": private_candidates,
    }
    PUBLIC_OUT.write_text(
        json.dumps(public_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    PRIVATE_OUT.parent.mkdir(parents=True, exist_ok=True)
    PRIVATE_OUT.write_text(
        json.dumps(private_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_parts = [
        "# Amendment 02 ambiguity solvability review\n",
        "Status: **PENDING HUMAN REVIEW — NOT FROZEN; NO INFERENCE**\n",
        (
            "Two unique transformed issue texts govern six model-specific cells. "
            "Review each unique text once.\n"
        ),
    ]
    for candidate in private_candidates:
        report_parts.extend(
            [
                f"## {candidate['candidate_id']}\n",
                f"- Original instance: `{candidate['original_instance_id']}`\n",
                f"- Reserve: `{candidate['proposed_reserve_instance_id']}`\n",
                f"- Difficulty: `{candidate['original_difficulty_band']}` → "
                f"`{candidate['replacement_difficulty_band']}`\n",
                f"- Perturbation: `{candidate['perturbation_type']}`\n",
                f"- Candidate SHA-256: `{candidate['candidate_sha256']}`\n",
                f"- Question flag: {candidate['questionable_flag']}\n",
                "### Original infeasible source issue\n",
                "~~~~text\n",
                candidate["source_original_issue_text"],
                "\n~~~~\n",
                "### Original reserve issue\n",
                "~~~~text\n",
                candidate["reserve_original_issue_text"],
                "\n~~~~\n",
                "### Proposed ambiguity-transformed reserve issue\n",
                "~~~~text\n",
                candidate["proposed_ambiguity_transformed_issue_text"],
                "\n~~~~\n",
                "### Exact textual diff\n",
                "~~~~diff\n",
                candidate["exact_textual_diff"],
                "\n~~~~\n",
                "### AI-only solvability rationale\n",
                candidate["solvability_rationale_ai_only"],
                "\n",
            ]
        )
    PRIVATE_REPORT.write_text("\n".join(report_parts), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": public_payload["status"],
                "unique_variants": len(public_candidates),
                "affected_cells": public_payload["affected_cell_count"],
                "candidate_ids": [row["candidate_id"] for row in public_candidates],
                "public_output": str(PUBLIC_OUT.relative_to(ROOT)),
                "private_output": str(PRIVATE_OUT.relative_to(ROOT)),
                "private_report": str(PRIVATE_REPORT.relative_to(ROOT)),
            }
        )
    )


if __name__ == "__main__":
    main()
