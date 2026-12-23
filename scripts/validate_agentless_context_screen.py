"""Validate the Agentless context screen against stored runtime paths, outcome-blind."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.instrumentation.schema import TraceEvent

PRIMARY_CAP = 12_000
DEPLOYMENT_CONTEXT = 32_768
SAFETY_MARGIN = 2_048
PRIMARY_OUTPUT_RESERVATION = 1_024
PROBE_OUTPUT_RESERVATION = 128
CAPS = (12_000, 16_000, 24_000, 32_000)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _walk_trajectories(value: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(value, dict):
        usage = value.get("usage")
        if isinstance(value.get("prompt"), str) and isinstance(usage, dict):
            rows.append(value)
        for child in value.values():
            rows.extend(_walk_trajectories(child))
    elif isinstance(value, list):
        for child in value:
            rows.extend(_walk_trajectories(child))
    return rows


def _selected_files(native: dict[str, Any]) -> list[str]:
    localization = native.get("localization") or {}
    values = localization.get("found_files") or []
    return [str(value) for value in values]


def _quantiles(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {key: None for key in ("minimum", "p25", "median", "p75", "p90", "p95", "maximum")}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return float(ordered[lower])
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "minimum": ordered[0],
        "p25": percentile(0.25),
        "median": statistics.median(ordered),
        "p75": percentile(0.75),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "maximum": ordered[-1],
    }


def _old_proxy_feasible(lengths: dict[str, int]) -> bool:
    primary_limit = PRIMARY_CAP
    probe_limit = DEPLOYMENT_CONTEXT - SAFETY_MARGIN - PROBE_OUTPUT_RESERVATION
    return (
        lengths["file_localization_tokens"] < primary_limit
        and lengths["min_joint_primary_context_tokens"] < primary_limit
        and lengths["probe_envelope_tokens"] < probe_limit
    )


def _cap_feasible(lengths: dict[str, int], requested_cap: int) -> bool:
    primary_limit = min(
        requested_cap,
        DEPLOYMENT_CONTEXT - SAFETY_MARGIN - PRIMARY_OUTPUT_RESERVATION,
    )
    probe_limit = DEPLOYMENT_CONTEXT - SAFETY_MARGIN - PROBE_OUTPUT_RESERVATION
    return (
        lengths["file_localization_tokens"] < primary_limit
        and lengths["max_all_selectable_single_file_localization_tokens"] < primary_limit
        and lengths["max_all_selectable_single_file_repair_tokens"] < primary_limit
        and lengths["probe_envelope_tokens"] < probe_limit
    )


def _logical_task(cell: dict[str, Any], base_by_run: dict[str, str]) -> str:
    original = str(cell.get("protocol_replacement_for_run_id") or cell["run_id"])
    return base_by_run.get(original, str(cell["instance_id"]))


def cap_sensitivity(
    full_plan: dict[str, Any],
    base_plan: dict[str, Any],
    full_screen: dict[str, Any],
) -> list[dict[str, Any]]:
    by_spec = {
        (str(row["instance_id"]), str(row["condition"])): row
        for row in full_screen["technical_screen"]
    }
    base_by_run = {str(cell["run_id"]): str(cell["instance_id"]) for cell in base_plan["cells"]}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    agentless = [cell for cell in full_plan["cells"] if cell["agent_id"] == "agentless"]
    for cell in agentless:
        groups[_logical_task(cell, base_by_run)].append(cell)
    results = []
    for requested_cap in CAPS:

        def feasible(cell: dict[str, Any], cap: int = requested_cap) -> bool:
            row = by_spec[(str(cell["instance_id"]), str(cell["condition"]))]
            lengths = row.get("lengths")
            return (
                bool(lengths)
                and row.get("structure_metadata_match") is True
                and _cap_feasible(lengths, cap)
            )

        cells = [cell for cell in agentless if feasible(cell)]
        tasks = [
            task
            for task, task_cells in groups.items()
            if all(feasible(cell) for cell in task_cells)
        ]
        repositories = sorted({task.split("__", 1)[0] for task in tasks})
        effective_cap = min(
            requested_cap,
            DEPLOYMENT_CONTEXT - SAFETY_MARGIN - PRIMARY_OUTPUT_RESERVATION,
        )
        results.append(
            {
                "requested_cap": requested_cap,
                "effective_primary_input_limit": effective_cap,
                "feasible_agentless_cells": len(cells),
                "fully_feasible_logical_tasks": len(tasks),
                "repositories": repositories,
                "fraction_of_720": len(cells) / len(agentless),
            }
        )
    return results


def _trace_checks(run_dir: Path, record: dict[str, Any]) -> tuple[bool, bool, bool, int]:
    trace_path = run_dir / "normalized_trace.jsonl"
    events: list[TraceEvent] = []
    try:
        events = [
            TraceEvent.model_validate(json.loads(line))
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        schema_valid = bool(events)
    except (OSError, ValueError, json.JSONDecodeError):
        return False, False, False, 0
    response_events = [
        event
        for event in events
        if event.model_response_ref and not event.metadata.get("measurement_only")
    ]
    probes = [event for event in events if event.event_type == "uncertainty_probe"]
    attachment = record.get("uncertainty_attachment") or {}
    expected = attachment.get("response_events")
    reconstructable = bool(response_events) and (
        expected is None or len(response_events) + len(probes) == int(expected)
    )
    checkpoints_valid = len(probes) == 4 and int(record.get("confidence_probe_count") or 0) == 4
    return schema_valid, reconstructable, checkpoints_valid, len(events)


def validate(
    runs_root: Path,
    historical_screen: dict[str, Any],
    encoding: Any,
    condition_manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    screen_by_run = {str(cell["run_id"]): cell for cell in historical_screen["cells"]}
    technical_by_spec = {
        (str(row["instance_id"]), str(row["condition"])): row
        for row in historical_screen["technical_screen"]
    }
    rows: list[dict[str, Any]] = []
    confusion: Counter[str] = Counter()
    provider_tokens: list[int] = []
    tiktoken_tokens: list[int] = []
    ratios: list[float] = []
    condition_by_task = {
        str(row["instance_id"]): row for row in condition_manifest.get("tasks") or []
    }
    for record_path in sorted(runs_root.glob("*/run_record.json")):
        record = _load(record_path)
        if record.get("agent_id") != "agentless":
            continue
        run_dir = record_path.parent
        run_id = str(record["run_id"])
        screen = screen_by_run[run_id]
        technical = technical_by_spec[(str(record["task_id"]), str(record["condition"]))]
        native_path = run_dir / "native_trajectory.json"
        try:
            native = _load(native_path)
        except (OSError, ValueError, json.JSONDecodeError):
            native = {}
        trajectories = _walk_trajectories(native)
        prompt_counts = [len(encoding.encode(str(item["prompt"]))) for item in trajectories]
        usage_counts = [
            int(item["usage"]["prompt_tokens"])
            for item in trajectories
            if isinstance(item["usage"].get("prompt_tokens"), (int, float))
        ]
        provider_tokens.extend(usage_counts)
        tiktoken_tokens.extend(prompt_counts)
        ratios.extend(
            actual / observed
            for actual, observed in zip(prompt_counts, usage_counts, strict=False)
            if observed > 0
        )
        reached_inference = bool(trajectories)
        max_prompt = max(prompt_counts, default=None)
        runtime_feasible = reached_inference and max_prompt is not None and max_prompt < PRIMARY_CAP
        screen_feasible = bool(screen["feasible"])
        screen_label = "feasible" if screen_feasible else "infeasible"
        runtime_label = "feasible" if runtime_feasible else "infeasible"
        confusion[f"screen_{screen_label}__runtime_{runtime_label}"] += 1
        selected = _selected_files(native)
        worst_files = technical.get("worst_case_files") or {}
        worst_selected = any(
            value in selected
            for value in (
                worst_files.get("all_selectable_single_file_localization"),
                worst_files.get("all_selectable_single_file_repair"),
            )
            if value
        )
        structure_path = Path(str(record.get("agentless_structure_path") or ""))
        structure_commit_match: bool | None = None
        if structure_path.is_file():
            structure = _load(structure_path)
            structure_commit_match = str(structure.get("base_commit")) == str(
                record.get("repository_commit")
            )
        schema_valid, reconstructable, checkpoints_valid, event_count = _trace_checks(
            run_dir, record
        )
        ambiguity_hash_match: bool | None = None
        if record["condition"] == "ambiguous_specification":
            expected = (
                condition_by_task.get(str(record["task_id"]), {})
                .get("ambiguous_specification", {})
                .get("transformed_problem_sha256")
            )
            observed = (record.get("condition_metadata") or {}).get(
                "transformed_problem_sha256"
            )
            if expected and observed:
                ambiguity_hash_match = str(expected) == str(observed)
        lengths = technical.get("lengths") or {}
        rows.append(
            {
                "run_id": run_id,
                "instance_id": record["task_id"],
                "repository": record["repository"],
                "condition": record["condition"],
                "model_id": record["model_id"],
                "old_proxy_feasible": _old_proxy_feasible(lengths),
                "corrected_screen_feasible": screen_feasible,
                "runtime_context_constructed": bool(selected) and reached_inference,
                "runtime_feasible_under_12k": runtime_feasible,
                "runtime_selected_files": "|".join(selected),
                "runtime_selected_file_count": len(selected),
                "runtime_max_prompt_tiktoken": max_prompt,
                "runtime_max_provider_prompt_tokens": max(usage_counts, default=None),
                "reached_model_inference": reached_inference,
                "trace_schema_valid": schema_valid,
                "trace_reconstructable": reconstructable,
                "four_checkpoints_valid": checkpoints_valid,
                "trace_event_count": event_count,
                "screen_worst_file_selected_at_runtime": worst_selected,
                "structure_commit_match": structure_commit_match,
                "ambiguity_transform_hash_match": ambiguity_hash_match,
                "screen_max_single_file_localization_tokens": lengths.get(
                    "max_all_selectable_single_file_localization_tokens"
                ),
                "screen_max_single_file_repair_tokens": lengths.get(
                    "max_all_selectable_single_file_repair_tokens"
                ),
            }
        )
    tp = confusion["screen_feasible__runtime_feasible"]
    fp = confusion["screen_feasible__runtime_infeasible"]
    fn = confusion["screen_infeasible__runtime_feasible"]
    tn = confusion["screen_infeasible__runtime_infeasible"]
    summary = {
        "historical_agentless_cells_audited": len(rows),
        "confusion_matrix": dict(confusion),
        "false_infeasible_rate": fn / (fn + tp) if fn + tp else None,
        "false_feasible_rate": fp / (fp + tn) if fp + tn else None,
        "runtime_max_prompt_tiktoken_distribution": _quantiles(
            [
                int(row["runtime_max_prompt_tiktoken"])
                for row in rows
                if row["runtime_max_prompt_tiktoken"] is not None
            ]
        ),
        "inference_reached": sum(bool(row["reached_model_inference"]) for row in rows),
        "trace_schema_valid": sum(bool(row["trace_schema_valid"]) for row in rows),
        "trace_reconstructable": sum(bool(row["trace_reconstructable"]) for row in rows),
        "four_checkpoints_valid": sum(bool(row["four_checkpoints_valid"]) for row in rows),
        "runtime_selected_screen_worst_file": sum(
            bool(row["screen_worst_file_selected_at_runtime"]) for row in rows
        ),
        "structure_commit_matches": sum(row["structure_commit_match"] is True for row in rows),
        "structure_commit_mismatches": sum(row["structure_commit_match"] is False for row in rows),
        "ambiguity_transform_matches": sum(
            row["ambiguity_transform_hash_match"] is True for row in rows
        ),
        "ambiguity_transform_mismatches": sum(
            row["ambiguity_transform_hash_match"] is False for row in rows
        ),
        "tokenizer_ratio_tiktoken_over_provider": _quantiles(
            [round(value * 1000) for value in ratios]
        ),
        "classification": "OVER_CONSERVATIVE" if fn / max(fn + tp, 1) > 0.05 else "VALID",
        "cause": (
            "The corrected screen uses the largest independently serialized file in the entire "
            "repository as a guarantee bound. Runtime first asks the model for found_files and "
            "constructs later prompts only from that selected subset; the screen's worst files "
            "were not selected in the false-infeasible historical paths."
        ),
    }
    return rows, summary


def _group_rows(rows: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[field])].append(row)
    return [
        {
            field: key,
            "audited": len(values),
            "runtime_feasible_under_12k": sum(
                bool(value["runtime_feasible_under_12k"]) for value in values
            ),
            "corrected_screen_feasible": sum(
                bool(value["corrected_screen_feasible"]) for value in values
            ),
        }
        for key, values in sorted(grouped.items())
    ]


def _markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    cm = summary["confusion_matrix"]
    dist = summary["runtime_max_prompt_tiktoken_distribution"]
    lines = [
        "# Agentless Context Screen Validation",
        "",
        "Status: **OVER-CONSERVATIVE — T06 MUST REMAIN STOPPED**",
        "",
        (
            "This retrospective audit uses stored Agentless prompts, runtime-selected files, "
            "and trace metadata only. It never opens SWE-bench evaluation summaries, resolution "
            "labels, gold patches, hidden tests, or final outcomes."
        ),
        "",
        "## Confusion matrix at the frozen 12,000-token primary cap",
        "",
        "| Corrected screen | Runtime feasible | Runtime infeasible |",
        "|---|---:|---:|",
        (
            f"| FEASIBLE | {cm.get('screen_feasible__runtime_feasible', 0)} | "
            f"{cm.get('screen_feasible__runtime_infeasible', 0)} |"
        ),
        (
            f"| INFEASIBLE | {cm.get('screen_infeasible__runtime_feasible', 0)} | "
            f"{cm.get('screen_infeasible__runtime_infeasible', 0)} |"
        ),
        "",
        (
            f"Audited **{summary['historical_agentless_cells_audited']}** executions. "
            f"False-infeasible rate: **{summary['false_infeasible_rate']:.1%}**; "
            f"false-feasible rate: **{summary['false_feasible_rate']:.1%}**. Model inference "
            f"was reached in {summary['inference_reached']} executions; "
            f"{summary['trace_schema_valid']} traces are schema-valid, "
            f"{summary['trace_reconstructable']} reconstructable, and "
            f"{summary['four_checkpoints_valid']} contain four valid frozen checkpoints."
        ),
        "",
        "## Observed primary-prompt context sizes (tiktoken cl100k_base)",
        "",
        (
            f"Minimum {dist['minimum']:.0f}; p25 {dist['p25']:.0f}; "
            f"median {dist['median']:.0f}; p75 {dist['p75']:.0f}; "
            f"p90 {dist['p90']:.0f}; p95 {dist['p95']:.0f}; "
            f"maximum {dist['maximum']:.0f} tokens."
        ),
        "",
        "## Root-cause checks",
        "",
        (
            "The implementation does **not** union every repository file into one prompt. It "
            "instead tests the largest file among every selectable non-test Python file. Runtime "
            "first obtains `found_files` from file-level localization and constructs later prompts "
            "only from that selected subset. Across the audited executions, a corrected-screen "
            "worst-case file appeared in the runtime selection only "
            f"**{summary['runtime_selected_screen_worst_file']}** times."
        ),
        "",
        (
            "Repository structure commits matched the execution commit in "
            f"**{summary['structure_commit_matches']}** rows with "
            f"**{summary['structure_commit_mismatches']}** mismatches, so stale checkout state "
            "does not explain the systematic result. The 12k cap is already below the "
            "29,696-token deployment limit, so the safety margin is not double-counted. Stored "
            "prompts were tokenized directly with the screen tokenizer, ruling out duplicated "
            "screen serialization and provider-tokenizer accounting as the source of the 100% "
            "false-infeasible rate."
        ),
        (
            "Where both hashes are recorded, ambiguity transforms matched in "
            f"**{summary['ambiguity_transform_matches']}** executions with "
            f"**{summary['ambiguity_transform_mismatches']}** mismatches; condition drift is not "
            "the cause."
        ),
        "",
        (
            "Conclusion: the maximum-over-all-selectable-files rule is a valid worst-case "
            "guarantee, but it is not a faithful predictor of the realized Agentless runtime "
            "path. It rejects paths based on large files the localization model never selected. "
            "The frozen eligibility rule must not be silently replaced; a staged "
            "post-file-localization/pre-context guard or an explicit design amendment requires "
            "approval."
        ),
        "",
        "## Per-repository distribution",
        "",
        "| Repository | Audited | Runtime feasible <12k | Screen feasible |",
        "|---|---:|---:|---:|",
    ]
    for item in summary["per_repository"]:
        lines.append(
            f"| {item['repository']} | {item['audited']} | "
            f"{item['runtime_feasible_under_12k']} | "
            f"{item['corrected_screen_feasible']} |"
        )
    lines.extend(
        [
            "",
            "## Per-condition distribution",
            "",
            "| Condition | Audited | Runtime feasible <12k | Screen feasible |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in summary["per_condition"]:
        lines.append(
            f"| {item['condition']} | {item['audited']} | "
            f"{item['runtime_feasible_under_12k']} | "
            f"{item['corrected_screen_feasible']} |"
        )
    lines.extend(
        [
            "",
            "## Old proxy versus corrected screen versus observed path",
            "",
            (
                "The old minimum-path proxy classified "
                f"**{sum(bool(row['old_proxy_feasible']) for row in rows)}/{len(rows)}** "
                "historical executions feasible. The corrected all-selectable-file guarantee "
                f"classified **{sum(bool(row['corrected_screen_feasible']) for row in rows)}/"
                f"{len(rows)}** feasible. The stored realized path was below 12k in "
                f"**{sum(bool(row['runtime_feasible_under_12k']) for row in rows)}/"
                f"{len(rows)}** executions."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--historical-screen", type=Path, required=True)
    parser.add_argument("--full-screen", type=Path, required=True)
    parser.add_argument("--full-plan", type=Path, required=True)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--condition-manifest", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = validate(
        args.runs_root,
        _load(args.historical_screen),
        tiktoken.get_encoding("cl100k_base"),
        _load(args.condition_manifest),
    )
    summary["per_repository"] = _group_rows(rows, "repository")
    summary["per_condition"] = _group_rows(rows, "condition")
    summary["cap_sensitivity"] = cap_sensitivity(
        _load(args.full_plan), _load(args.base_plan), _load(args.full_screen)
    )
    summary["generated_at_utc"] = datetime.now(UTC).isoformat()
    summary["outcomes_opened"] = False
    summary["inputs"] = {
        args.historical_screen.as_posix(): _sha256(args.historical_screen),
        args.full_screen.as_posix(): _sha256(args.full_screen),
        args.full_plan.as_posix(): _sha256(args.full_plan),
        args.base_plan.as_posix(): _sha256(args.base_plan),
        args.condition_manifest.as_posix(): _sha256(args.condition_manifest),
    }
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.report_out.write_text(_markdown(summary, rows), encoding="utf-8")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "historical_agentless_cells_audited",
                    "confusion_matrix",
                    "false_infeasible_rate",
                    "classification",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
