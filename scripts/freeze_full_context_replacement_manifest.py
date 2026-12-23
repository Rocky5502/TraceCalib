from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from scripts.prepare_context_replacement_candidate import replacement_run_id
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from prepare_context_replacement_candidate import replacement_run_id

AMENDMENT_ID = "swebench-core-v1.5-amendment-01-context-feasibility"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_candidate_evidence(
    paths: list[Path],
    existing_source_by_candidate: dict[tuple[str, str], str],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    evidence: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in paths:
        screen = _load(path)
        if screen.get("status") != "PASS" or screen.get("outcome_independent") is not True:
            raise ValueError(f"Candidate screen is not an outcome-independent PASS: {path}")
        forbidden = set(screen.get("forbidden_inputs") or [])
        required_forbidden = {
            "gold_patch",
            "test_patch",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "model_output",
            "resolved",
            "RQ_result",
        }
        if not required_forbidden.issubset(forbidden):
            raise ValueError(f"Candidate screen lacks forbidden-input declaration: {path}")
        for row in screen.get("technical_screen") or []:
            candidate_key = (str(row["instance_id"]), str(row["condition"]))
            source_instance = str(
                screen.get("source_instance_id")
                or existing_source_by_candidate.get(candidate_key)
                or ""
            )
            if not source_instance:
                raise ValueError(f"Candidate screen lacks source identity: {path}")
            key = (source_instance, candidate_key[0], candidate_key[1])
            current = evidence.get(key)
            normalized = {
                "source_instance_id": source_instance,
                "instance_id": candidate_key[0],
                "condition": candidate_key[1],
                "feasible": bool(row["feasible"]),
                "reasons": list(row.get("reasons") or []),
                "estimated_token_lengths": row.get("lengths"),
                "structure_metadata_match": row.get("structure_metadata_match"),
                "screen_path": path.as_posix(),
                "screen_sha256": _sha256(path),
                "primary_input_limit_tokens": int(
                    screen["rule"]["primary_input_limit_tokens"]
                ),
                "probe_input_limit_tokens": int(
                    screen["rule"]["probe_input_limit_tokens"]
                ),
            }
            if current is not None and current != normalized:
                raise ValueError(f"Conflicting candidate evidence for {key}")
            evidence[key] = normalized
    return evidence


def select_first_eligible_reserve(
    ordered_reserve: list[dict[str, Any]],
    *,
    source_instance: str,
    condition: str,
    evidence: dict[tuple[str, str, str], dict[str, Any]],
    used_instances: set[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None, list[dict[str, Any]]]:
    checked: list[dict[str, Any]] = []
    if not ordered_reserve:
        return None, None, "no_same_repository_difficulty_reserve", checked
    for reserve in ordered_reserve:
        instance_id = str(reserve["instance_id"])
        if instance_id in used_instances:
            checked.append(
                {
                    "instance_id": instance_id,
                    "reserve_position": int(reserve["reserve_position"]),
                    "status": "skipped_already_used",
                }
            )
            continue
        candidate = evidence.get((source_instance, instance_id, condition))
        if candidate is None:
            checked.append(
                {
                    "instance_id": instance_id,
                    "reserve_position": int(reserve["reserve_position"]),
                    "status": "missing_identical_condition_screen",
                }
            )
            return None, None, "first_available_reserve_not_screened", checked
        checked.append(
            {
                "instance_id": instance_id,
                "reserve_position": int(reserve["reserve_position"]),
                "status": "feasible" if candidate["feasible"] else "infeasible",
                "screen_sha256": candidate["screen_sha256"],
            }
        )
        if candidate["feasible"]:
            return reserve, candidate, None, checked
    return None, None, "all_frozen_reserves_infeasible_or_used", checked


def _counts(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, int]:
    counter = Counter("|".join(str(row[field]) for field in fields) for row in rows)
    return dict(sorted(counter.items()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute and freeze every Amendment 01 context replacement only when complete "
            "outcome-independent reserve-screen evidence exists"
        )
    )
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
        "--existing-manifest",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/context_feasibility_replacement_manifest.json"
        ),
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.json")
    )
    parser.add_argument(
        "--candidate-screen-dir",
        type=Path,
        default=Path("artifacts/protocol_amendments/candidates"),
    )
    parser.add_argument(
        "--reserved-instance",
        action="append",
        default=[],
        help=(
            "Reserve an instance for a separately governed amendment path. "
            "May be supplied more than once."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/context_feasibility_full_replacement_manifest.json"
        ),
    )
    args = parser.parse_args()

    screen = _load(args.screen)
    reserve = _load(args.reserve_order)
    existing = _load(args.existing_manifest)
    tasks = _load(args.tasks)
    if screen.get("status") != "PASS" or screen.get("outcome_independent") is not True:
        raise ValueError("The frozen 720-cell screen is not an outcome-independent PASS")
    if reserve.get("status") != "FROZEN" or reserve.get("outcome_independent") is not True:
        raise ValueError("The frozen reserve order is unavailable")
    if existing.get("amendment_id") != AMENDMENT_ID:
        raise ValueError("Existing replacement manifest does not belong to Amendment 01")

    source_tasks = {str(row["instance_id"]): row for row in tasks["tasks"]}
    reserve_sources = {
        str(row["source_instance_id"]): row for row in reserve["sources"]
    }
    infeasible_cells = [row for row in screen["cells"] if not row["feasible"]]
    source_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in infeasible_cells:
        source_groups[(str(row["instance_id"]), str(row["condition"]))].append(row)

    existing_groups: dict[tuple[str, str], dict[str, Any]] = {}
    selected = existing.get("selected_replacement") or {}
    if selected:
        existing_key = (
            str(selected["source_instance_id"]),
            str(selected["condition"]),
        )
        existing_groups[existing_key] = selected

    existing_source_by_candidate = {
        (str(row["replacement_instance_id"]), str(row["condition"])): str(
            row["source_instance_id"]
        )
        for row in existing_groups.values()
    }
    candidate_paths = sorted(args.candidate_screen_dir.rglob("*.screen.json"))
    candidate_evidence = load_candidate_evidence(
        candidate_paths, existing_source_by_candidate
    )

    used_instances = set(str(value) for value in args.reserved_instance) | {
        str(row["replacement_instance_id"]) for row in existing_groups.values()
    }
    relationships: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []

    for (source_instance, condition), cells in sorted(source_groups.items()):
        source_task = source_tasks[source_instance]
        reserve_source = reserve_sources[source_instance]
        existing_group = existing_groups.get((source_instance, condition))
        checked: list[dict[str, Any]] = []
        if existing_group is not None:
            replacement_instance = str(existing_group["replacement_instance_id"])
            replacement = next(
                row
                for row in reserve_source["ordered_reserve"]
                if row["instance_id"] == replacement_instance
            )
            replacement_screen = candidate_evidence.get(
                (source_instance, replacement_instance, condition)
            )
            if replacement_screen is None or not replacement_screen["feasible"]:
                raise ValueError("Frozen existing replacement lacks matching feasible evidence")
            checked = [
                {
                    "instance_id": replacement_instance,
                    "reserve_position": int(replacement["reserve_position"]),
                    "status": "frozen_existing_selection",
                    "screen_sha256": replacement_screen["screen_sha256"],
                }
            ]
            blocker = None
            selection_origin = "existing_frozen_manifest"
        else:
            replacement, replacement_screen, blocker, checked = select_first_eligible_reserve(
                list(reserve_source["ordered_reserve"]),
                source_instance=source_instance,
                condition=condition,
                evidence=candidate_evidence,
                used_instances=used_instances,
            )
            selection_origin = "precomputed_from_frozen_reserve_order"

        if blocker is not None or replacement is None or replacement_screen is None:
            group_blocker = {
                "source_instance_id": source_instance,
                "condition": condition,
                "affected_cell_count": len(cells),
                "reason": blocker,
                "repository": source_task["repo"],
                "difficulty": source_task["difficulty"],
                "partition": source_task["partition"],
                "checked_reserves": checked,
            }
            blockers.append(group_blocker)
            groups.append(group_blocker | {"status": "BLOCKED"})
            continue

        replacement_instance = str(replacement["instance_id"])
        used_instances.add(replacement_instance)
        group_rows = []
        for cell in sorted(cells, key=lambda row: str(row["run_id"])):
            row = {
                "original_instance": source_instance,
                "replacement_instance": replacement_instance,
                "original_run_id": cell["run_id"],
                "replacement_run_id": replacement_run_id(
                    str(cell["run_id"]), replacement_instance
                ),
                "model": cell["model_key"],
                "agent": cell["agent_id"],
                "condition": condition,
                "seed": cell["seed"],
                "reason_for_infeasibility": list(cell.get("reasons") or []),
                "original_token_estimate": cell.get("estimated_token_lengths"),
                "replacement_token_estimate": replacement_screen[
                    "estimated_token_lengths"
                ],
                "context_threshold": {
                    "primary_input_limit_tokens": replacement_screen[
                        "primary_input_limit_tokens"
                    ],
                    "probe_input_limit_tokens": replacement_screen[
                        "probe_input_limit_tokens"
                    ],
                    "comparison": "serialized_input_tokens < applicable_limit",
                },
                "reserve_rank": replacement["deterministic_rank"],
                "reserve_position": replacement["reserve_position"],
                "original_repository": source_task["repo"],
                "replacement_repository": replacement["repo"],
                "repository_preserved": source_task["repo"] == replacement["repo"],
                "original_split": source_task["partition"],
                "replacement_split": reserve_source["partition_to_preserve"],
                "split_preserved": (
                    source_task["partition"] == reserve_source["partition_to_preserve"]
                ),
                "original_difficulty": source_task["difficulty"],
                "replacement_difficulty": replacement["difficulty"],
                "difficulty_preserved": (
                    source_task["difficulty"] == replacement["difficulty"]
                ),
                "protocol_amendment_id": AMENDMENT_ID,
                "replacement_screen_sha256": replacement_screen["screen_sha256"],
                "selection_origin": selection_origin,
            }
            relationships.append(row)
            group_rows.append(row["replacement_run_id"])
        groups.append(
            {
                "source_instance_id": source_instance,
                "condition": condition,
                "status": "SELECTED",
                "replacement_instance_id": replacement_instance,
                "reserve_position": replacement["reserve_position"],
                "relationship_count": len(group_rows),
                "replacement_run_ids": group_rows,
                "checked_reserves": checked,
            }
        )

    duplicate_keys = Counter(
        (
            row["replacement_instance"],
            row["model"],
            row["agent"],
            row["condition"],
            row["seed"],
        )
        for row in relationships
    )
    duplicate_cells = [list(key) for key, count in duplicate_keys.items() if count > 1]
    instance_groups: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in relationships:
        instance_groups[row["replacement_instance"]].add(
            (row["original_instance"], row["condition"])
        )
    reserve_reuse = {
        key: sorted([list(value) for value in values])
        for key, values in instance_groups.items()
        if len(values) > 1
    }
    selected_instances = set(source_tasks)
    replacement_selected_overlap = sorted(
        {row["replacement_instance"] for row in relationships} & selected_instances
    )
    source_condition_counts = _counts(infeasible_cells, ("condition",))
    replacement_condition_counts = _counts(relationships, ("condition",))
    source_model_agent_counts = _counts(infeasible_cells, ("model_key", "agent_id"))
    replacement_model_agent_counts = _counts(relationships, ("model", "agent"))
    preservation_failures = [
        row["replacement_run_id"]
        for row in relationships
        if not (
            row["repository_preserved"]
            and row["split_preserved"]
            and row["difficulty_preserved"]
        )
    ]
    complete = len(relationships) == len(infeasible_cells) and not blockers
    checks = {
        "repository_split_leakage": {
            "passed": not replacement_selected_overlap and not preservation_failures,
            "replacement_selected_instance_overlap": replacement_selected_overlap,
            "preservation_failures": preservation_failures,
        },
        "duplicate_task_condition_cells": {
            "passed": not duplicate_cells,
            "duplicates": duplicate_cells,
        },
        "reserve_reuse_conflicts": {
            "passed": not reserve_reuse,
            "conflicts": reserve_reuse,
        },
        "condition_balance": {
            "passed": source_condition_counts == replacement_condition_counts,
            "source": source_condition_counts,
            "replacement": replacement_condition_counts,
        },
        "model_agent_balance": {
            "passed": source_model_agent_counts == replacement_model_agent_counts,
            "source": source_model_agent_counts,
            "replacement": replacement_model_agent_counts,
        },
    }
    all_checks_pass = all(value["passed"] for value in checks.values())
    status = "FROZEN" if complete and all_checks_pass else "BLOCKED_INCOMPLETE"
    payload = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "status": status,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "outcome_independent": True,
        "inference_performed": False,
        "selection_rule_sha256": _sha256(args.reserve_order),
        "frozen_screen_sha256": _sha256(args.screen),
        "prior_replacement_manifest_sha256": _sha256(args.existing_manifest),
        "candidate_screen_count": len(candidate_paths),
        "infeasible_cell_count": len(infeasible_cells),
        "assigned_cell_count": len(relationships),
        "unassigned_cell_count": len(infeasible_cells) - len(relationships),
        "infeasible_task_condition_count": len(source_groups),
        "assigned_task_condition_count": sum(row["status"] == "SELECTED" for row in groups),
        "blocked_task_condition_count": len(blockers),
        "groups": groups,
        "relationships": relationships,
        "checks": checks,
        "blockers": blockers,
        "freeze_eligible": complete and all_checks_pass,
    }
    _write(args.output, payload)
    digest = _sha256(args.output)
    digest_path = args.output.with_suffix(args.output.suffix + ".sha256")
    digest_path.write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": status,
                "assigned_cells": len(relationships),
                "unassigned_cells": len(infeasible_cells) - len(relationships),
                "blocked_groups": len(blockers),
                "sha256": digest,
            }
        )
    )
    if status != "FROZEN":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
