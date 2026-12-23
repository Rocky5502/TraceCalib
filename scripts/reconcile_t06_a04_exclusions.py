"""Reconstruct and apply Amendment-04 guard-stop governance.

The decision pass reads only frozen plan/protocol metadata, frozen reserve and
replacement inventories, task metadata, and append-only context-guard logs.  It
does not read predictions, patches, evaluations, harness reports, or RQ outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 12_000
OUTCOME_FIELDS = {
    "resolved",
    "success",
    "harness_outcome",
    "patch_quality",
    "gold_patch",
    "hidden_tests",
    "rq_metrics",
}


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify_candidates(candidates: list[dict[str, Any]]) -> str:
    """Classify from the outcome-independent candidate contract only."""
    normalized = [
        {
            key: value
            for key, value in candidate.items()
            if key not in OUTCOME_FIELDS
        }
        for candidate in candidates
    ]
    if not normalized:
        return "B"
    if any(row.get("final_eligibility") == "eligible_feasible" for row in normalized):
        return "A"
    if normalized and all(
        row.get("final_eligibility")
        in {
            "guard_stopped",
            "frozen_screen_infeasible",
            "reserved_or_consumed",
            "condition_variant_unavailable",
        }
        for row in normalized
    ):
        return "B"
    return "D"


def _guard_stop(run_id: str, runs_root: Path) -> dict[str, Any]:
    path = runs_root / run_id / "agentless_context_guard.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    stops = [
        row
        for row in events
        if row.get("event") == "request_guard_decision" and row.get("allowed") is False
    ]
    if len(stops) != 1:
        raise ValueError(f"Expected exactly one guard STOP for {run_id}; got {len(stops)}")
    stop = stops[0]
    if int(stop.get("cap_tokens", -1)) != LIMIT or stop.get("outcome_opened") is not False:
        raise ValueError(f"Guard contract drift for {run_id}")
    return stop


def _ordered_candidates(
    source_instance: str,
    reserve_sources: dict[str, dict[str, Any]],
    level2_clean: dict[str, Any],
) -> list[dict[str, Any]]:
    source = reserve_sources.get(source_instance)
    if source and source.get("ordered_reserve"):
        return [dict(row) for row in source["ordered_reserve"]]
    if source_instance == "pydata__xarray-3993":
        rows = list(level2_clean["excluded_candidates"]) + list(
            level2_clean["eligible_candidates"]
        )
        return sorted(rows, key=lambda row: int(row["frozen_band_position"]))
    return []


def build_reconciliation(
    *,
    plan: dict[str, Any],
    protocol: dict[str, Any],
    reserve: dict[str, Any],
    replacements: dict[str, Any],
    tasks: dict[str, Any],
    level2_clean: dict[str, Any],
    runs_root: Path,
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    if protocol.get("status") != "FROZEN" or protocol.get("amendment_id") != (
        "swebench-core-v1.5-amendment-04-staged-agentless-context-guard"
    ):
        raise ValueError("Amendment 04 is not frozen")
    if reserve.get("status") != "FROZEN":
        raise ValueError("Generic reserve order is not frozen")
    if replacements.get("status") != "FROZEN":
        raise ValueError("Replacement inventory is not frozen")

    by_run = {str(row["run_id"]): row for row in plan["cells"]}
    selected = [by_run[run_id] for run_id in plan["tranche_selection"]["run_ids"]]
    reserve_sources = {str(row["source_instance_id"]): row for row in reserve["sources"]}
    task_by_id = {str(row["instance_id"]): row for row in tasks["tasks"]}
    relations = list(replacements["relationships"])
    reserved_by: dict[str, list[dict[str, Any]]] = {}
    for relation in relations:
        reserved_by.setdefault(str(relation["replacement_instance"]), []).append(relation)

    cases: list[dict[str, Any]] = []
    for cell in selected:
        run_id = str(cell["run_id"])
        guard_path = runs_root / run_id / "agentless_context_guard.jsonl"
        if not guard_path.is_file():
            continue
        events = [
            json.loads(line)
            for line in guard_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        if not any(
            row.get("event") == "request_guard_decision" and row.get("allowed") is False
            for row in events
        ):
            continue
        stop = _guard_stop(run_id, runs_root)
        relation = next(
            (row for row in relations if str(row.get("replacement_run_id")) == run_id),
            None,
        )
        source_instance = str(
            relation["original_instance"] if relation else cell["instance_id"]
        )
        source_task = task_by_id[source_instance]
        ordered = _ordered_candidates(source_instance, reserve_sources, level2_clean)
        candidate_rows: list[dict[str, Any]] = []
        current_instance = str(cell["instance_id"]) if relation else None
        for order_index, candidate in enumerate(ordered, start=1):
            instance_id = str(candidate["instance_id"])
            metadata = task_by_id.get(instance_id, {})
            reservations = reserved_by.get(instance_id, [])
            approved_ambiguity = any(
                row.get("condition") == "ambiguous_specification"
                and (row.get("human_ambiguity_approval") or {}).get("status") == "APPROVED"
                for row in reservations
            )
            condition_compatible = cell["condition"] != "ambiguous_specification" or (
                instance_id == current_instance and approved_ambiguity
            )
            if instance_id == current_instance:
                eligibility = "guard_stopped"
                reason = (
                    f"Frozen preflight candidate reached runtime but Amendment-04 request "
                    f"{stop['request_index']} was {stop['input_tokens']} tokens > {LIMIT}."
                )
                feasible = False
            elif not condition_compatible:
                eligibility = "condition_variant_unavailable"
                reason = "No frozen, human-approved ambiguity variant exists for this candidate."
                feasible = None
            elif instance_id == "pydata__xarray-6744":
                eligibility = "frozen_screen_infeasible"
                reason = "Frozen clean screen: 12,105 tokens >= 12,000."
                feasible = False
            elif reservations:
                eligibility = "reserved_or_consumed"
                reason = "Reserved by the frozen replacement manifest for another logical group."
                feasible = None
            else:
                eligibility = "unscreened_candidate"
                reason = "No exact frozen feasibility result exists for this source-condition."
                feasible = None
            candidate_rows.append(
                {
                    "order": order_index,
                    "instance_id": instance_id,
                    "repository": (
                        metadata.get("repo")
                        or candidate.get("repository")
                        or candidate.get("repo")
                    ),
                    "partition": (
                        metadata.get("partition")
                        or candidate.get("split_to_preserve")
                        or source_task["partition"]
                    ),
                    "model_compatible": True,
                    "agent_compatible": True,
                    "condition_compatible": condition_compatible,
                    "feasible": feasible,
                    "final_eligibility": eligibility,
                    "rejection_reason": reason,
                    "reserved_or_consumed": bool(reservations),
                    "reservation_run_ids": sorted(
                        str(row["replacement_run_id"]) for row in reservations
                    ),
                }
            )
        decision = classify_candidates(candidate_rows)
        final_decisions = {
            "A": "VALID_REPLACEMENT_AVAILABLE -> PREPARE_FROZEN_REPLACEMENT",
            "B": "REPLACEMENT_HIERARCHY_EXHAUSTED -> GOVERNED_TECHNICAL_EXCLUSION",
            "D": "UNSCREENED_CANDIDATE_REMAINS -> TECHNICAL_SCREEN_REQUIRED",
        }
        cases.append(
            {
                "run_id": run_id,
                "original_planned_run_id": (
                    str(relation["original_run_id"]) if relation else run_id
                ),
                "task": source_instance,
                "executed_instance": str(cell["instance_id"]),
                "repository": source_task["repo"],
                "partition": source_task["partition"],
                "model": cell["model_key"],
                "agent": cell["agent_id"],
                "condition": cell["condition"],
                "seed": cell["seed"],
                "stage1_selected_files": stop["selected_files"],
                "stop_request": {
                    "phase": stop["phase"],
                    "request_index": stop["request_index"],
                    "serialized_input_tokens": stop["input_tokens"],
                    "threshold_tokens": stop["cap_tokens"],
                    "predicate": stop["predicate"],
                    "captured_at_utc": stop["captured_at_utc"],
                },
                "candidates": candidate_rows,
                "classification": decision,
                "final_deterministic_decision": final_decisions[decision],
            }
        )
    if not cases:
        raise ValueError("Expected at least one Amendment-04 guard-stop case")
    classification_counts = {
        label: sum(case["classification"] == label for case in cases)
        for label in ("A", "B", "C", "D")
    }
    pending = classification_counts["C"] + classification_counts["D"]
    return {
        "schema_version": 1,
        "status": (
            "FROZEN_HIERARCHY_EXHAUSTED"
            if pending == 0 and classification_counts["A"] == 0
            else "PENDING_TECHNICAL_SCREEN"
        ),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol": protocol["amendment_id"],
        "decision_rule": protocol["governance_after_guard_stop"],
        "outcome_independent": True,
        "inference_performed": False,
        "forbidden_inputs_read": [],
        "tranche_id": plan.get("tranche_id"),
        "classification_counts": classification_counts,
        "replacement_cells_to_execute": classification_counts["A"],
        "governed_technical_exclusions": classification_counts["B"],
        "unresolved_guard_stops": pending,
        "cases": cases,
        "input_hashes": input_hashes,
    }


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Amendment-04 exclusion reconciliation",
        "",
        (
        "Status: **"
            f"{payload['status']} — {payload['governed_technical_exclusions']} governed "
            f"technical exclusions; {payload['unresolved_guard_stops']} unresolved**"
        ),
        "",
        "This reconciliation used only frozen plan/protocol/task/reserve metadata and the "
        "append-only guard logs. It did not read outcomes, patches, harness results, gold "
        "patches, hidden tests, or RQ metrics. No inference or replacement execution occurred.",
        "",
    ]
    for case in payload["cases"]:
        stop = case["stop_request"]
        lines.extend(
            [
                f"## `{case['run_id']}`",
                "",
                f"- Original position: `{case['original_planned_run_id']}`",
                (
                    f"- Task/repository/partition: `{case['task']}` / "
                    f"`{case['repository']}` / `{case['partition']}`"
                ),
                (
                    f"- Model/agent/condition/seed: `{case['model']}` / "
                    f"`{case['agent']}` / `{case['condition']}` / `{case['seed']}`"
                ),
                (
                    "- Stage-1 files: "
                    + ", ".join(f"`{value}`" for value in case["stage1_selected_files"])
                ),
                f"- STOP request: `{stop['phase']}` request `{stop['request_index']}`, "
                f"{stop['serialized_input_tokens']:,} tokens > {stop['threshold_tokens']:,}",
                "",
                (
                    "| Order | Candidate | Repository / partition | Compatibility | "
                    "Frozen result / rejection | Reserved |"
                ),
                "|---:|---|---|---|---|---|",
            ]
        )
        for row in case["candidates"]:
            compatibility = (
                "model+agent+condition"
                if row["condition_compatible"]
                else "model+agent; no frozen condition variant"
            )
            lines.append(
                f"| {row['order']} | `{row['instance_id']}` | `{row['repository']}` / "
                f"`{row['partition']}` | {compatibility} | {row['rejection_reason']} | "
                f"{'yes' if row['reserved_or_consumed'] else 'no'} |"
            )
        lines.extend(
            [
                "",
                f"Final deterministic decision: **{case['classification']} — "
                f"{case['final_deterministic_decision']}.**",
                "",
            ]
        )
    lines.extend(["## Frozen input hashes", ""])
    lines.extend(f"- `{path}`: `{digest}`" for path, digest in payload["input_hashes"].items())
    return "\n".join(lines) + "\n"


def apply_governance(payload: dict[str, Any], runs_root: Path, artifact_path: Path) -> None:
    digest = sha256(artifact_path)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    for case in payload["cases"]:
        if case["classification"] != "B":
            continue
        run_dir = runs_root / case["run_id"]
        record_path = run_dir / "run_record.json"
        record = load(record_path)
        if record.get("status") != "protocol_exclusion":
            raise ValueError(f"Refusing governance update for {case['run_id']}: status drift")
        existing = record.get("protocol_exclusion_governance") or {}
        if existing:
            if (
                existing.get("status") == "FROZEN_HIERARCHY_EXHAUSTED"
                and existing.get("reconciliation_sha256") == digest
            ):
                continue
            if existing.get("status") != "FROZEN_HIERARCHY_EXHAUSTED":
                raise ValueError(f"Governance already recorded for {case['run_id']}")
        archive = (
            ROOT
            / "artifacts/protocol_amendments/amendment04_governance_archive"
            / hashlib.sha256(case["run_id"].encode()).hexdigest()[:16]
            / stamp
        )
        archive.mkdir(parents=True)
        shutil.copy2(record_path, archive / "run_record.before.json")
        record["protocol_exclusion_governance"] = {
            "status": "FROZEN_HIERARCHY_EXHAUSTED",
            "classification": "TECHNICAL_EXCLUSION_CONTEXT_INFEASIBLE",
            "counts_as_agent_failure": False,
            "counts_as_resolved_success": False,
            "missingness": "structural_not_missing_at_random",
            "reconciliation_artifact": artifact_path.relative_to(ROOT).as_posix(),
            "reconciliation_sha256": digest,
            "outcome_independent": True,
            "inference_performed": False,
            "supersedes_reconciliation_sha256": existing.get("reconciliation_sha256"),
        }
        temporary = record_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temporary.replace(record_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("artifacts/full_study_tranche_06_amendment04_plan.json"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        "plan": ROOT / args.plan,
        "protocol": ROOT
        / "artifacts/protocol_amendments/"
        "swebench-core-v1.5-amendment-04-staged-agentless-context-guard.json",
        "reserve": ROOT / "artifacts/protocol_amendments/context_feasibility_reserve_order.json",
        "replacements": ROOT / "artifacts/frozen/full_replacement_manifest.json",
        "tasks": ROOT / "artifacts/study_task_manifest.amendment02.json",
        "level2_clean": ROOT
        / "artifacts/protocol_amendments/amendment_02_level2_clean_reserve_order.json",
        "amendment03": ROOT
        / "artifacts/protocol_amendments/"
        "swebench-core-v1.5-amendment-03-context-screening.json",
        "amendment02": ROOT
        / "artifacts/protocol_amendments/"
        "swebench-core-v1.5-amendment-02-replacement-governance.json",
        "ambiguity_candidates": ROOT
        / "artifacts/protocol_amendments/amendment_02_ambiguity_candidates.json",
    }
    payload = build_reconciliation(
        plan=load(paths["plan"]),
        protocol=load(paths["protocol"]),
        reserve=load(paths["reserve"]),
        replacements=load(paths["replacements"]),
        tasks=load(paths["tasks"]),
        level2_clean=load(paths["level2_clean"]),
        runs_root=ROOT / "artifacts/runs",
        input_hashes={path.relative_to(ROOT).as_posix(): sha256(path) for path in paths.values()},
    )
    out = ROOT / args.out
    report = ROOT / args.report
    if out.exists():
        if not (args.apply and out.is_file() and report.is_file()):
            raise FileExistsError("Refusing to overwrite reconciliation artifacts")
        payload = load(out)
        if payload.get("status") not in {
            "FROZEN_HIERARCHY_EXHAUSTED",
            "PENDING_TECHNICAL_SCREEN",
        }:
            raise ValueError("Existing reconciliation artifact has an invalid status")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        report.parent.mkdir(parents=True, exist_ok=True)
        if report.exists():
            archive = (
                ROOT
                / "artifacts/protocol_amendments/attempt_archive"
                / f"{report.stem}.{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.md"
            )
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report, archive)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        out.with_suffix(out.suffix + ".sha256").write_text(
            f"{sha256(out)}  {out.name}\n", encoding="utf-8"
        )
        report.write_text(render_report(payload), encoding="utf-8")
    if args.apply:
        apply_governance(payload, ROOT / "artifacts/runs", out)
    print(json.dumps({"status": payload["status"], **payload["classification_counts"]}))


if __name__ == "__main__":
    main()
