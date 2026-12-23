from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AMENDMENT_ID = "swebench-core-v1.5-amendment-01-context-feasibility"
FAILED_RUN_ID = (
    "study-qwen3-8b-agentless-retrieval-degradation-seed-20260825-"
    "pytest-dev-pytest-6202"
)
SOURCE_INSTANCE = "pytest-dev__pytest-6202"
SOURCE_CONDITION = "retrieval_degradation"
REPLACEMENT_INSTANCE = "pytest-dev__pytest-7982"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze SWE-bench-core Amendment 01")
    parser.add_argument(
        "--screen",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/agentless_context_feasibility_screen.json"
        ),
    )
    parser.add_argument(
        "--reserve-order",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/context_feasibility_reserve_order.json"
        ),
    )
    parser.add_argument(
        "--replacement-screen",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/candidates/pytest-dev--pytest-7982.screen.json"
        ),
    )
    parser.add_argument(
        "--replacement-tasks",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/candidates/"
            "pytest-dev--pytest-7982.task_manifest.json"
        ),
    )
    parser.add_argument(
        "--replacement-conditions",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/candidates/"
            "pytest-dev--pytest-7982.condition_manifest.json"
        ),
    )
    parser.add_argument(
        "--replacement-plan",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/candidates/pytest-dev--pytest-7982.screen_plan.json"
        ),
    )
    parser.add_argument(
        "--base-plan", type=Path, default=Path("artifacts/full_study_plan.json")
    )
    parser.add_argument(
        "--tranche-01-plan",
        type=Path,
        default=Path("artifacts/full_study_tranche_01_plan.json"),
    )
    parser.add_argument(
        "--base-protocol",
        type=Path,
        default=Path("artifacts/swebench_core_protocol_freeze.json"),
    )
    args = parser.parse_args()

    screen = _load(args.screen)
    reserve = _load(args.reserve_order)
    replacement_screen = _load(args.replacement_screen)
    replacement_tasks = _load(args.replacement_tasks)
    replacement_conditions = _load(args.replacement_conditions)
    replacement_plan = _load(args.replacement_plan)
    base_plan = _load(args.base_plan)
    tranche_01 = _load(args.tranche_01_plan)
    base_protocol = _load(args.base_protocol)
    if screen.get("status") != "PASS" or screen["summary"]["candidate_agentless_cells"] != 720:
        raise ValueError("Complete 720-cell feasibility PASS is required")
    if replacement_screen.get("status") != "PASS" or replacement_screen["summary"][
        "feasible_cells"
    ] != 3:
        raise ValueError("The first frozen reserve candidate does not pass all three model cells")
    if reserve.get("status") != "FROZEN":
        raise ValueError("Reserve order is not frozen")

    generated_at = datetime.now(UTC).isoformat()
    infeasible_cells = [row for row in screen["cells"] if not row["feasible"]]
    screen_by_run = {str(row["run_id"]): row for row in screen["cells"]}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in infeasible_cells:
        groups[(str(row["instance_id"]), str(row["condition"]))].append(row)
    replacement_by_model = {
        str(row["model_key"]): row for row in replacement_plan["cells"]
    }
    selected_source_rows = groups[(SOURCE_INSTANCE, SOURCE_CONDITION)]
    selected_relationships = []
    for source_row in sorted(selected_source_rows, key=lambda row: row["model_key"]):
        replacement_row = replacement_by_model[str(source_row["model_key"])]
        selected_relationships.append(
            {
                "source_run_id": source_row["run_id"],
                "source_instance_id": SOURCE_INSTANCE,
                "replacement_run_id": replacement_row["run_id"],
                "replacement_instance_id": REPLACEMENT_INSTANCE,
                "model_key": source_row["model_key"],
                "agent_id": "agentless",
                "condition": SOURCE_CONDITION,
                "seed": source_row["seed"],
                "source_preflight_status": "infeasible",
                "replacement_preflight_status": "feasible",
            }
        )
    replacement_manifest_path = Path(
        "artifacts/protocol_amendments/context_feasibility_replacement_manifest.json"
    )
    replacement_manifest = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "status": "FROZEN_WITH_REMAINING_DETERMINISTIC_REPLACEMENTS_PENDING",
        "generated_at_utc": generated_at,
        "selection_rule_sha256": _sha256(args.reserve_order),
        "outcome_independent": True,
        "infeasible_cell_count": len(infeasible_cells),
        "infeasible_task_condition_count": len(groups),
        "selected_replacement": {
            "source_instance_id": SOURCE_INSTANCE,
            "condition": SOURCE_CONDITION,
            "replacement_instance_id": REPLACEMENT_INSTANCE,
            "reserve_position": 1,
            "repository": "pytest-dev/pytest",
            "difficulty": "<15 min fix",
            "partition": "calibration",
            "relationships": selected_relationships,
            "replacement_screen_sha256": _sha256(args.replacement_screen),
        },
        "remaining_groups": [
            {
                "source_instance_id": instance_id,
                "condition": condition,
                "source_run_ids": sorted(str(row["run_id"]) for row in rows),
                "status": "PENDING_FIRST_FEASIBLE_RESERVE_IN_FROZEN_ORDER",
            }
            for (instance_id, condition), rows in sorted(groups.items())
            if (instance_id, condition) != (SOURCE_INSTANCE, SOURCE_CONDITION)
        ],
        "preserved_original_failure": {
            "run_id": FAILED_RUN_ID,
            "status": "infrastructure_failure_rerunnable",
            "run_record": f"artifacts/runs/{FAILED_RUN_ID}/run_record.json",
            "run_record_sha256": _sha256(
                Path("artifacts/runs") / FAILED_RUN_ID / "run_record.json"
            ),
            "must_not_be_deleted_relabelled_or_blindly_rerun": True,
        },
    }
    _write(replacement_manifest_path, replacement_manifest)

    amendment_path = Path(
        "artifacts/protocol_amendments/"
        "swebench-core-v1.5-amendment-01-context-feasibility.json"
    )
    amendment = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "parent_protocol": "swebench-core-v1.5",
        "status": "FROZEN",
        "frozen_at_utc": generated_at,
        "trigger": (
            "A genuine Qwen Agentless retrieval-degradation attempt produced two measured "
            "responses, then the frozen upstream context bound rejected its remaining file."
        ),
        "classification": "infrastructure_failure_not_agent_failure",
        "scientific_endpoints_changed": False,
        "new_hypothesis_introduced": False,
        "rule": screen["rule"],
        "outcome_independence": {
            "loaded_dataset_columns": screen["loaded_dataset_columns"],
            "forbidden_inputs": screen["forbidden_inputs"],
            "gold_or_outcome_fields_used": False,
        },
        "screen_summary": screen["summary"],
        "screen_by_condition": dict(Counter(row["condition"] for row in infeasible_cells)),
        "screen_by_model": dict(Counter(row["model_key"] for row in infeasible_cells)),
        "replacement_policy": {
            "reserve_order_frozen_before_replacement_inference": True,
            "preserves": [
                "repository",
                "difficulty",
                "partition",
                "model",
                "agent",
                "condition",
                "seed",
            ],
            "select_first_identically_screened_feasible_candidate": True,
        },
        "artifacts": {
            "screen": str(args.screen).replace("\\", "/"),
            "screen_sha256": _sha256(args.screen),
            "reserve_order": str(args.reserve_order).replace("\\", "/"),
            "reserve_order_sha256": _sha256(args.reserve_order),
            "replacement_manifest": str(replacement_manifest_path).replace("\\", "/"),
            "replacement_manifest_sha256": _sha256(replacement_manifest_path),
        },
        "original_attempt_preservation": replacement_manifest[
            "preserved_original_failure"
        ],
    }
    _write(amendment_path, amendment)

    report_path = Path("reports/PROTOCOL_AMENDMENT_01.md")
    infeasible_specs = screen["summary"]["infeasible_task_condition_specifications"]
    report_path.write_text(
        f"""# Protocol Amendment 01: deterministic context feasibility

Frozen: {generated_at}

Parent protocol: `swebench-core-v1.5`
Status: **FROZEN**

## Observed failure

The preserved run `{FAILED_RUN_ID}` produced two genuine, measured Agentless responses and four
complete uncertainty probes. Before another inference request, upstream Agentless could not bound
the selected file under the frozen 12,000-token prompt cap. The run therefore remains an
infrastructure failure, not an agent failure; its record and attempt history are immutable.

## Deterministic rule

The preflight verifies prepared-structure existence and metadata, serializes the initial structure
prompt, ranks a model-free candidate set from issue/path properties, and serializes candidates
through the frozen compressed localization, full-file localization fallback, and repair templates.
It uses `cl100k_base`, a 12,000-token primary cap, a 32,768-token deployment context, a 2,048-token
safety margin, a 1,024-token primary-output reservation, and a separate 128-token probe reservation.
At least one ranked candidate must fit all primary prompt forms; the fixed probe envelope must fit
30,592 tokens.

The process loads only `instance_id`, `repo`, `base_commit`, and `problem_statement` from the
benchmark dataset. It does not load or use gold patches, test patches, hidden-test lists, model
responses, correctness, resolution outcomes, or RQ results.

## Candidate-pool result

- Agentless cells screened: **720**
- Feasible: **{screen['summary']['feasible_cells']}**
- Technically infeasible: **{screen['summary']['infeasible_cells']}**
- Unique task-condition specifications screened: **180**
- Infeasible task-condition specifications: **{infeasible_specs}**
- Infeasible cells by model: **24 Qwen / 24 Mistral / 24 Gemma**
- Infeasible cells by condition: **6 ambiguity / 24 clean / 42 retrieval degradation**

## Replacement selection

Before replacement inference, 400 unselected SWE-bench Verified tasks were ordered within repository
and difficulty strata by ascending SHA-256 rank. A replacement keeps partition, model, agent,
condition, and seed. The first pytest reserve is `{REPLACEMENT_INSTANCE}` (reserve position 1). It
passes the identical retrieval-degradation preflight for all three local model cells: 693 tokens for
the initial localization prompt, 480 tokens for the maximum joint candidate prompt, and 3,725 tokens
for the probe envelope.

The source-to-replacement relationship is explicit in the replacement manifest. Other infeasible
groups remain blocked from inference until the first feasible reserve in their already frozen order
is screened and recorded.

## Manuscript implications

The methods, threats-to-validity, and reproducibility material must disclose this uniform technical
eligibility amendment and the preserved infrastructure attempt. It is not a new hypothesis and does
not change success, failure, calibration, intervention, or portability endpoints. Bounded-tranche
values remain operational validation and must not populate final RQ result cells.
""",
        encoding="utf-8",
    )

    final_tasks_path = Path("artifacts/study_task_manifest.amendment01.json")
    final_conditions_path = Path("artifacts/study_condition_manifest.amendment01.json")
    _write(final_tasks_path, replacement_tasks)
    _write(final_conditions_path, replacement_conditions)

    amended_protocol_path = Path(
        "artifacts/swebench_core_protocol_freeze.amendment01.json"
    )
    amended_protocol = dict(base_protocol)
    amended_protocol["freeze_id"] = "swebench-core-v1.5-amendment-01"
    amended_protocol["status"] = "FROZEN"
    amended_protocol["candidate_blockers"] = []
    amended_protocol["generated_at_utc"] = generated_at
    amended_protocol["parent_protocol_sha256"] = _sha256(args.base_protocol)
    amended_protocol["amendment_id"] = AMENDMENT_ID
    amended_files = dict(base_protocol.get("files") or {})
    for path in (
        Path("docs/EXPERIMENT_PROTOCOL.md"),
        Path("scripts/screen_agentless_context_feasibility.py"),
        Path("scripts/freeze_context_feasibility_reserve_order.py"),
        Path("scripts/prepare_context_replacement_candidate.py"),
        Path("scripts/run_full_study.py"),
        args.screen,
        args.reserve_order,
        replacement_manifest_path,
        amendment_path,
        report_path,
        final_tasks_path,
        final_conditions_path,
    ):
        amended_files[str(path).replace("\\", "/")] = _sha256(path)
    amended_protocol["files"] = amended_files
    _write(amended_protocol_path, amended_protocol)

    selected_map = {row["source_run_id"]: row for row in selected_relationships}
    amended_cells = []
    for base_cell in base_plan["cells"]:
        run_id = str(base_cell["run_id"])
        if run_id in selected_map:
            relation = selected_map[run_id]
            replacement_cell = dict(
                replacement_by_model[str(relation["model_key"])]
            )
            replacement_cell["technical_feasibility"] = "feasible_replacement"
            replacement_cell["protocol_replacement_for_run_id"] = run_id
            amended_cells.append(replacement_cell)
            continue
        cell = dict(base_cell)
        screened = screen_by_run.get(run_id)
        if screened and not screened["feasible"]:
            cell["technical_feasibility"] = (
                "infeasible_pending_deterministic_replacement"
            )
            cell["technical_feasibility_reasons"] = screened["reasons"]
        elif screened:
            cell["technical_feasibility"] = "feasible"
        else:
            cell["technical_feasibility"] = "not_applicable_non_agentless"
        amended_cells.append(cell)
    if len(amended_cells) != 1440 or len({row["run_id"] for row in amended_cells}) != 1440:
        raise ValueError("Amended plan must preserve exactly 1,440 unique cells")

    amended_plan = dict(base_plan)
    amended_plan["status"] = "READY"
    amended_plan["generated_at_utc"] = generated_at
    amended_plan["protocol_blockers"] = []
    amended_plan["amendment_id"] = AMENDMENT_ID
    amended_plan["pending_deterministic_replacements"] = len(infeasible_cells) - len(
        selected_relationships
    )
    amended_plan["inputs"] = dict(base_plan["inputs"])
    amended_plan["inputs"]["tasks_sha256"] = _sha256(final_tasks_path)
    amended_plan["inputs"]["conditions_sha256"] = _sha256(final_conditions_path)
    amended_plan["inputs"]["protocol_sha256"] = _sha256(amended_protocol_path)
    amended_plan["inputs"]["context_feasibility_screen_sha256"] = _sha256(args.screen)
    amended_plan["inputs"]["replacement_manifest_sha256"] = _sha256(
        replacement_manifest_path
    )
    amended_plan["cells"] = amended_cells
    amended_plan_path = Path("artifacts/full_study_plan.amendment01.json")
    _write(amended_plan_path, amended_plan)

    by_run = {str(row["run_id"]): row for row in amended_cells}
    front = []
    for original in tranche_01["cells"][:18]:
        replacement = selected_map.get(str(original["run_id"]))
        run_id = replacement["replacement_run_id"] if replacement else original["run_id"]
        front.append(by_run[str(run_id)])
    front_ids = {str(row["run_id"]) for row in front}
    tranche_02 = dict(amended_plan)
    tranche_02["generated_at_utc"] = generated_at
    tranche_02["tranche_id"] = "swebench-core-v1.5-amendment-01-tranche-02"
    tranche_02["tranche_selection"] = {
        "kind": "balanced_acceptance_tranche_02",
        "requested_cells": 18,
        "run_ids": [str(row["run_id"]) for row in front],
        "selection_is_outcome_blind": True,
    }
    tranche_02["cells"] = [
        *front,
        *(row for row in amended_cells if str(row["run_id"]) not in front_ids),
    ]
    tranche_02_path = Path("artifacts/full_study_tranche_02_plan.json")
    _write(tranche_02_path, tranche_02)

    run_manifest = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "status": "READY_FOR_ELIGIBLE_BATCHES_WITH_PENDING_REPLACEMENTS_GUARDED",
        "generated_at_utc": generated_at,
        "requested_cells": 1440,
        "feasible_original_agentless_cells": screen["summary"]["feasible_cells"],
        "infeasible_original_agentless_cells": len(infeasible_cells),
        "selected_replacement_cells": len(selected_relationships),
        "pending_replacement_cells": len(infeasible_cells) - len(selected_relationships),
        "executor_guard": (
            "Cells marked infeasible_pending_deterministic_replacement are refused before "
            "server or agent execution."
        ),
        "plan": str(amended_plan_path).replace("\\", "/"),
        "plan_sha256": _sha256(amended_plan_path),
        "tranche_02_plan": str(tranche_02_path).replace("\\", "/"),
        "tranche_02_plan_sha256": _sha256(tranche_02_path),
        "replacement_manifest": str(replacement_manifest_path).replace("\\", "/"),
        "cells": [
            {
                "run_id": row["run_id"],
                "instance_id": row["instance_id"],
                "model_key": row["model_key"],
                "agent_id": row["agent_id"],
                "condition": row["condition"],
                "seed": row["seed"],
                "technical_feasibility": row["technical_feasibility"],
                "protocol_replacement_for_run_id": row.get(
                    "protocol_replacement_for_run_id"
                ),
            }
            for row in amended_cells
        ],
    }
    run_manifest_path = Path("artifacts/full_study_run_manifest.amendment01.json")
    _write(run_manifest_path, run_manifest)
    print(
        json.dumps(
            {
                "status": amendment["status"],
                "feasible_cells": screen["summary"]["feasible_cells"],
                "infeasible_cells": len(infeasible_cells),
                "selected_replacement": REPLACEMENT_INSTANCE,
                "tranche_02_front": len(front),
                "pending_replacement_cells": run_manifest[
                    "pending_replacement_cells"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
