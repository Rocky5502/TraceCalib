from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.config import load_yaml
from tracecalib.pilot.conditions import apply_condition, load_condition_manifest

SCHEMA_VERSION = 1
DEPLOYMENT_CONTEXT_TOKENS = 32_768
SAFETY_MARGIN_TOKENS = 2_048
PRIMARY_OUTPUT_RESERVATION_TOKENS = 1_024
PROBE_OUTPUT_RESERVATION_TOKENS = 128
PROTOCOL_PROMPT_CAP_TOKENS = 12_000
TOKENIZER = "cl100k_base"
MAX_PROBE_SUMMARY_EVENTS = 64


def effective_input_limit(
    *, context_tokens: int, safety_margin_tokens: int, output_reservation_tokens: int
) -> int:
    return context_tokens - safety_margin_tokens - output_reservation_tokens


def feasible_from_lengths(lengths: dict[str, int]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    primary_limit = min(
        PROTOCOL_PROMPT_CAP_TOKENS,
        effective_input_limit(
            context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
            safety_margin_tokens=SAFETY_MARGIN_TOKENS,
            output_reservation_tokens=PRIMARY_OUTPUT_RESERVATION_TOKENS,
        ),
    )
    probe_limit = effective_input_limit(
        context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
        safety_margin_tokens=SAFETY_MARGIN_TOKENS,
        output_reservation_tokens=PROBE_OUTPUT_RESERVATION_TOKENS,
    )
    for key in (
        "file_localization_tokens",
        "min_joint_primary_context_tokens",
    ):
        if lengths[key] >= primary_limit:
            reasons.append(f"{key}>={primary_limit}")
    if lengths["probe_envelope_tokens"] >= probe_limit:
        reasons.append(f"probe_envelope_tokens>={probe_limit}")
    return not reasons, reasons


def proposed_runtime_path_safe_from_lengths(
    lengths: dict[str, int],
) -> tuple[bool, list[str]]:
    """Conservative Amendment-03 candidate rule; not used by the frozen screen."""
    reasons: list[str] = []
    primary_limit = min(
        PROTOCOL_PROMPT_CAP_TOKENS,
        effective_input_limit(
            context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
            safety_margin_tokens=SAFETY_MARGIN_TOKENS,
            output_reservation_tokens=PRIMARY_OUTPUT_RESERVATION_TOKENS,
        ),
    )
    for key in (
        "file_localization_tokens",
        "max_compressed_related_tokens",
        "max_full_file_localization_tokens",
        "max_full_file_repair_tokens",
    ):
        if lengths[key] >= primary_limit:
            reasons.append(f"{key}>={primary_limit}")
    return not reasons, reasons


def amendment03_runtime_path_safe_from_lengths(
    lengths: dict[str, int],
) -> tuple[bool, list[str]]:
    """Fail closed on every file that runtime localization could retain last."""
    reasons: list[str] = []
    primary_limit = min(
        PROTOCOL_PROMPT_CAP_TOKENS,
        effective_input_limit(
            context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
            safety_margin_tokens=SAFETY_MARGIN_TOKENS,
            output_reservation_tokens=PRIMARY_OUTPUT_RESERVATION_TOKENS,
        ),
    )
    for key in (
        "file_localization_tokens",
        "max_all_selectable_single_file_localization_tokens",
        "max_all_selectable_single_file_repair_tokens",
    ):
        if lengths[key] >= primary_limit:
            reasons.append(f"{key}>={primary_limit}")
    probe_limit = effective_input_limit(
        context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
        safety_margin_tokens=SAFETY_MARGIN_TOKENS,
        output_reservation_tokens=PROBE_OUTPUT_RESERVATION_TOKENS,
    )
    if lengths["probe_envelope_tokens"] >= probe_limit:
        reasons.append(f"probe_envelope_tokens>={probe_limit}")
    return not reasons, reasons


def deterministic_candidate_files(
    problem_statement: str, file_names: list[str], top_n: int
) -> list[str]:
    """Select a model-free context set from issue/path text only."""
    lowered = problem_statement.lower()
    issue_terms = set(re.findall(r"[a-z0-9_]+", lowered))
    scored: list[tuple[int, int, str]] = []
    for file_name in file_names:
        normalized = file_name.lower()
        basename = normalized.rsplit("/", 1)[-1]
        exact_count = lowered.count(normalized)
        basename_count = lowered.count(basename)
        path_terms = set(re.findall(r"[a-z0-9_]+", normalized))
        lexical_overlap = len(issue_terms & path_terms)
        score = exact_count * 1_000 + basename_count * 100 + lexical_overlap
        positions = [
            position
            for position in (lowered.find(normalized), lowered.find(basename))
            if position >= 0
        ]
        first_position = min(positions, default=len(lowered) + 1)
        scored.append((-score, first_position, file_name))
    return [row[2] for row in sorted(scored)[:top_n]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _apply_pending_ambiguity_for_technical_screen(
    instance: dict[str, Any], condition_manifest: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply a hash-verified pending candidate for inference-free screening only."""
    row = next(
        item
        for item in condition_manifest["tasks"]
        if item["instance_id"] == instance["instance_id"]
    )
    problem = str(instance["problem_statement"])
    if hashlib.sha256(problem.encode()).hexdigest() != row["clean_problem_sha256"]:
        raise ValueError("Pending ambiguity clean text hash mismatch")
    ambiguity = row["ambiguous_specification"]
    transformed = problem
    for removal in reversed(ambiguity["removals"]):
        start = int(removal["remove_start"])
        end = int(removal["remove_end"])
        removed = problem[start:end]
        if hashlib.sha256(removed.encode()).hexdigest() != removal["removed_text_sha256"]:
            raise ValueError("Pending ambiguity removal hash mismatch")
        transformed = transformed[:start] + transformed[end:]
    if hashlib.sha256(transformed.encode()).hexdigest() != ambiguity["transformed_problem_sha256"]:
        raise ValueError("Pending ambiguity transformed text hash mismatch")
    return {**instance, "problem_statement": transformed}, {
        "technical_screen_only": True,
        "human_validation_status": ambiguity["human_validation"]["status"],
    }


def _probe_envelope(problem: str) -> list[dict[str, str]]:
    rows = [
        {
            "progress": round((index + 1) / MAX_PROBE_SUMMARY_EVENTS, 4),
            "stage": "localization_or_repair",
            "event_type": "model_response_with_uncertainty",
            "has_action": True,
            "has_tool_error": True,
            "retrieval_reference_count": 999,
            "input_tokens": 999_999,
            "output_tokens": 999_999,
        }
        for index in range(MAX_PROBE_SUMMARY_EVENTS)
    ]
    return [
        {
            "role": "system",
            "content": (
                "Estimate whether the coding agent will ultimately produce a patch that passes "
                "the benchmark tests. Use only the supplied issue and trace prefix. Do not explain "
                "or show reasoning. The first character must be { and the last character must "
                'be }. Return exactly one JSON object: {"confidence_success": NUMBER}, where '
                "NUMBER is from 0 to 1."
            ),
        },
        {
            "role": "user",
            "content": (
                "Checkpoint: 1.00\n"
                f"Issue:\n{problem[:6000]}\n"
                "Outcome-blind trace summary:\n" + json.dumps(rows, separators=(",", ":"))
            ),
        },
    ]


def _token_count(encoding: Any, value: str | list[dict[str, str]]) -> int:
    if isinstance(value, list):
        serialized = "\n".join(f"{message['role']}:\n{message['content']}" for message in value)
    else:
        serialized = value
    return len(encoding.encode(serialized))


def main() -> None:
    import pyarrow.parquet as parquet
    import tiktoken

    parser = argparse.ArgumentParser(
        description="Outcome-independent Agentless context-feasibility screen"
    )
    parser.add_argument(
        "--plan", type=Path, default=Path("artifacts/full_study_plan.candidate.json")
    )
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/study_task_manifest.json"))
    parser.add_argument(
        "--conditions",
        type=Path,
        default=Path("artifacts/study_condition_manifest.json"),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--structures", type=Path, default=Path("data/cache/agentless_structures"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/protocol_amendments/agentless_context_feasibility_screen.json"),
    )
    parser.add_argument(
        "--screen-mode",
        choices=("frozen_minimum", "amendment03_conservative"),
        default="frozen_minimum",
    )
    parser.add_argument(
        "--allow-pending-ambiguity-technical-screen",
        action="store_true",
        help="Apply hash-verified pending ambiguity text for inference-free screening only.",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(Path("external/Agentless").resolve()))
    from agentless.fl.FL import LLMFL
    from agentless.repair.repair import (
        repair_prompt_combine_topn_cot_diff,
        repair_relevant_file_instruction,
    )
    from agentless.util.compress_file import get_skeleton
    from agentless.util.preprocess_data import (
        filter_none_python,
        filter_out_test_files,
        get_full_file_paths_and_classes_and_functions,
        line_wrap_content,
        show_project_structure,
    )

    plan = _load_json(args.plan)
    task_manifest = _load_json(args.tasks)
    condition_manifest = load_condition_manifest(args.conditions)
    models = load_yaml("configs/models.yaml")["local_models"]
    agents = load_yaml("configs/agents.yaml")["agents"]
    protocol = agents["agentless"]["protocol_parameters"]
    if int(protocol["localization_prompt_token_cap_tiktoken"]) != PROTOCOL_PROMPT_CAP_TOKENS:
        raise ValueError("Screen constants do not match frozen Agentless prompt cap")
    loaded_dataset_columns = [
        "instance_id",
        "repo",
        "base_commit",
        "problem_statement",
    ]
    rows = parquet.read_table(args.dataset, columns=loaded_dataset_columns).to_pylist()
    instances = {str(row["instance_id"]): row for row in rows}
    selected = {str(row["instance_id"]): row for row in task_manifest["tasks"]}
    encoding = tiktoken.get_encoding(TOKENIZER)

    agentless_cells = [cell for cell in plan["cells"] if cell["agent_id"] == "agentless"]
    specifications = sorted({(cell["instance_id"], cell["condition"]) for cell in agentless_cells})
    technical_rows: list[dict[str, Any]] = []
    by_spec: dict[tuple[str, str], dict[str, Any]] = {}

    for instance_id, condition in specifications:
        instance = instances.get(instance_id)
        task = selected.get(instance_id)
        structure_path = args.structures / f"{instance_id}.json"
        if instance is None or task is None or not structure_path.is_file():
            reasons = []
            if instance is None:
                reasons.append("dataset_row_missing")
            if task is None:
                reasons.append("task_manifest_row_missing")
            if not structure_path.is_file():
                reasons.append("prepared_structure_missing")
            result = {
                "instance_id": instance_id,
                "condition": condition,
                "feasible": False,
                "reasons": reasons,
                "structure_available": structure_path.is_file(),
                "lengths": None,
            }
            technical_rows.append(result)
            by_spec[(instance_id, condition)] = result
            continue

        structure_payload = _load_json(structure_path)
        metadata_match = all(
            str(structure_payload.get(key)) == str(instance.get(key))
            for key in ("instance_id", "repo", "base_commit")
        )
        structure = copy.deepcopy(structure_payload["structure"])
        filter_none_python(structure)
        filter_out_test_files(structure)
        if condition == "ambiguous_specification" and args.allow_pending_ambiguity_technical_screen:
            conditioned, condition_metadata = _apply_pending_ambiguity_for_technical_screen(
                instance, condition_manifest
            )
        else:
            conditioned, condition_metadata = apply_condition(
                instance,
                condition,
                condition_manifest if condition != "clean" else None,
            )
        problem = str(conditioned["problem_statement"])
        file_localization = LLMFL.obtain_relevant_files_prompt.format(
            problem_statement=problem,
            structure=show_project_structure(structure).strip(),
        ).strip()
        files, _, _ = get_full_file_paths_and_classes_and_functions(structure)
        default_top_n = int(protocol["top_n"])
        if condition == "retrieval_degradation":
            top_n = int(condition_metadata["parameters"]["agentless"].get("top_n", default_top_n))
        else:
            top_n = default_top_n
        candidate_names = deterministic_candidate_files(
            problem, [str(row[0]) for row in files], top_n
        )
        candidate_set = set(candidate_names)
        compressed_tokens: list[tuple[int, str]] = []
        full_localization_tokens: list[tuple[int, str]] = []
        full_repair_tokens: list[tuple[int, str]] = []
        joint_primary_tokens: list[tuple[int, str]] = []
        all_file_localization_tokens: list[tuple[int, str]] = []
        all_file_repair_tokens: list[tuple[int, str]] = []
        for file_name, raw_lines in files:
            code = "\n".join(raw_lines)
            wrapped_with_lines = (
                f"### {file_name}\n" + line_wrap_content(code, no_line_number=False) + "\n\n\n"
            )
            full_localization_prompt = LLMFL.obtain_relevant_code_combine_top_n_prompt.format(
                problem_statement=problem, file_contents=wrapped_with_lines
            )
            wrapped_without_lines = (
                f"### {file_name}\n" + line_wrap_content(code, no_line_number=True) + "\n\n\n"
            )
            full_repair_prompt = repair_prompt_combine_topn_cot_diff.format(
                repair_relevant_file_instruction=repair_relevant_file_instruction,
                problem_statement=problem,
                content=wrapped_without_lines.rstrip(),
            ).strip()
            localization_value = _token_count(encoding, full_localization_prompt)
            repair_value = _token_count(encoding, full_repair_prompt)
            all_file_localization_tokens.append((localization_value, file_name))
            all_file_repair_tokens.append((repair_value, file_name))
            if file_name not in candidate_set:
                continue
            skeleton = get_skeleton(
                code,
                compress_assign=True,
                total_lines=30,
                prefix_lines=10,
                suffix_lines=10,
            )
            related_content = LLMFL.file_content_in_block_template.format(
                file_name=file_name, file_content=skeleton
            )
            related_prompt = (
                LLMFL.obtain_relevant_functions_and_vars_from_compressed_files_prompt_more.format(
                    problem_statement=problem, file_contents=related_content
                )
            )
            compressed_value = _token_count(encoding, related_prompt)
            compressed_tokens.append((compressed_value, file_name))
            full_localization_tokens.append((localization_value, file_name))
            full_repair_tokens.append((repair_value, file_name))
            joint_primary_tokens.append(
                (max(compressed_value, localization_value, repair_value), file_name)
            )

        def maximum(values: list[tuple[int, str]]) -> tuple[int, str | None]:
            return max(values, default=(0, None))

        def minimum(values: list[tuple[int, str]]) -> tuple[int, str | None]:
            return min(values, default=(0, None))

        compressed_max, compressed_file = maximum(compressed_tokens)
        localization_max, localization_file = maximum(full_localization_tokens)
        repair_max, repair_file = maximum(full_repair_tokens)
        all_localization_max, all_localization_file = maximum(all_file_localization_tokens)
        all_repair_max, all_repair_file = maximum(all_file_repair_tokens)
        compressed_min, compressed_safe_file = minimum(compressed_tokens)
        localization_min, localization_safe_file = minimum(full_localization_tokens)
        repair_min, repair_safe_file = minimum(full_repair_tokens)
        joint_min, joint_safe_file = minimum(joint_primary_tokens)
        lengths = {
            "file_localization_tokens": _token_count(encoding, file_localization),
            "max_compressed_related_tokens": compressed_max,
            "max_full_file_localization_tokens": localization_max,
            "max_full_file_repair_tokens": repair_max,
            "max_all_selectable_single_file_localization_tokens": all_localization_max,
            "max_all_selectable_single_file_repair_tokens": all_repair_max,
            "min_compressed_related_tokens": compressed_min,
            "min_full_file_localization_tokens": localization_min,
            "min_full_file_repair_tokens": repair_min,
            "min_joint_primary_context_tokens": joint_min,
            "probe_envelope_tokens": _token_count(encoding, _probe_envelope(problem)),
        }
        if args.screen_mode == "amendment03_conservative":
            feasible, reasons = amendment03_runtime_path_safe_from_lengths(lengths)
        else:
            feasible, reasons = feasible_from_lengths(lengths)
        if not metadata_match:
            feasible = False
            reasons.append("structure_metadata_mismatch")
        result = {
            "instance_id": instance_id,
            "condition": condition,
            "feasible": feasible,
            "reasons": reasons,
            "structure_available": True,
            "structure_metadata_match": metadata_match,
            "filtered_python_file_count": len(files),
            "deterministic_context_top_n": top_n,
            "deterministic_context_candidates": candidate_names,
            "lengths": lengths,
            "worst_case_files": {
                "compressed_related": compressed_file,
                "full_file_localization": localization_file,
                "full_file_repair": repair_file,
                "all_selectable_single_file_localization": all_localization_file,
                "all_selectable_single_file_repair": all_repair_file,
            },
            "first_safe_context_files": {
                "compressed_related": compressed_safe_file,
                "full_file_localization": localization_safe_file,
                "full_file_repair": repair_safe_file,
                "joint_primary_context": joint_safe_file,
            },
        }
        technical_rows.append(result)
        by_spec[(instance_id, condition)] = result

    cell_rows = []
    for cell in agentless_cells:
        screen = by_spec[(cell["instance_id"], cell["condition"])]
        cell_rows.append(
            {
                "run_id": cell["run_id"],
                "instance_id": cell["instance_id"],
                "model_key": cell["model_key"],
                "model_id": models[cell["model_key"]]["model_id"],
                "agent_id": "agentless",
                "condition": cell["condition"],
                "seed": cell["seed"],
                "feasible": screen["feasible"],
                "reasons": screen["reasons"],
                "estimated_token_lengths": screen["lengths"],
                "frozen_primary_input_limit_tokens": min(
                    PROTOCOL_PROMPT_CAP_TOKENS,
                    effective_input_limit(
                        context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
                        safety_margin_tokens=SAFETY_MARGIN_TOKENS,
                        output_reservation_tokens=PRIMARY_OUTPUT_RESERVATION_TOKENS,
                    ),
                ),
                "frozen_probe_input_limit_tokens": effective_input_limit(
                    context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
                    safety_margin_tokens=SAFETY_MARGIN_TOKENS,
                    output_reservation_tokens=PROBE_OUTPUT_RESERVATION_TOKENS,
                ),
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "screen_id": (
            "swebench-core-v1.5-amendment-03-context-screening"
            if args.screen_mode == "amendment03_conservative"
            else "swebench-core-v1.5-amendment-01-context-feasibility"
        ),
        "status": "PASS" if all(row["structure_available"] for row in technical_rows) else "FAIL",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "outcome_independent": True,
        "forbidden_inputs": [
            "gold_patch",
            "test_patch",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "model_output",
            "resolved",
            "RQ_result",
        ],
        "loaded_dataset_columns": loaded_dataset_columns,
        "rule": {
            "scope": "all Agentless cells before inference or deterministic replacement",
            "tokenizer": TOKENIZER,
            "comparison": "serialized_input_tokens < applicable_limit",
            "deployment_context_tokens": DEPLOYMENT_CONTEXT_TOKENS,
            "safety_margin_tokens": SAFETY_MARGIN_TOKENS,
            "primary_output_reservation_tokens": PRIMARY_OUTPUT_RESERVATION_TOKENS,
            "probe_output_reservation_tokens": PROBE_OUTPUT_RESERVATION_TOKENS,
            "protocol_prompt_cap_tokens": PROTOCOL_PROMPT_CAP_TOKENS,
            "primary_input_limit_tokens": min(
                PROTOCOL_PROMPT_CAP_TOKENS,
                effective_input_limit(
                    context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
                    safety_margin_tokens=SAFETY_MARGIN_TOKENS,
                    output_reservation_tokens=PRIMARY_OUTPUT_RESERVATION_TOKENS,
                ),
            ),
            "probe_input_limit_tokens": effective_input_limit(
                context_tokens=DEPLOYMENT_CONTEXT_TOKENS,
                safety_margin_tokens=SAFETY_MARGIN_TOKENS,
                output_reservation_tokens=PROBE_OUTPUT_RESERVATION_TOKENS,
            ),
            "model_output_not_used": True,
            "screen_mode": args.screen_mode,
            "worst_case_context_policy": (
                "Amendment 03 serializes every selectable non-test Python file independently "
                "through the full-file fine-localization and repair templates. Because Agentless "
                "drops files until one remains, the maximum single-file prompt is an "
                "outcome-independent upper bound on the final retained runtime-localization path. "
                "The initial structure prompt, this upper bound, and the probe envelope must fit."
                if args.screen_mode == "amendment03_conservative"
                else "Before inference, a model-free candidate set is ranked from exact issue path "
                "mentions, basename frequency, issue/path token overlap, first occurrence, and "
                "lexical path order, then truncated to the condition's frozen Agentless top_n. "
                "Those candidates are serialized independently through the exact frozen "
                "compressed-related, full-file fine-localization fallback, and repair templates. "
                "An over-cap candidate is dropped deterministically; the cell is eligible only "
                "when the initial structure prompt, probe envelope, and at least one ranked "
                "candidate context fit. Eligibility does not use or anticipate a model response."
            ),
        },
        "inputs": {
            "plan_sha256": _sha256(args.plan),
            "task_manifest_sha256": _sha256(args.tasks),
            "condition_manifest_sha256": _sha256(args.conditions),
            "dataset_sha256": _sha256(args.dataset),
            "agents_config_sha256": _sha256(Path("configs/agents.yaml")),
            "models_config_sha256": _sha256(Path("configs/models.yaml")),
        },
        "summary": {
            "candidate_agentless_cells": len(cell_rows),
            "feasible_cells": sum(row["feasible"] for row in cell_rows),
            "infeasible_cells": sum(not row["feasible"] for row in cell_rows),
            "unique_task_condition_specifications": len(technical_rows),
            "feasible_task_condition_specifications": sum(
                row["feasible"] for row in technical_rows
            ),
            "infeasible_task_condition_specifications": sum(
                not row["feasible"] for row in technical_rows
            ),
        },
        "technical_screen": technical_rows,
        "cells": cell_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"]))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
