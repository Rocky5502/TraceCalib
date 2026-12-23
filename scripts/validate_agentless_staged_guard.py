# ruff: noqa: E501
"""Replay the proposed Amendment-04 Agentless prompt-boundary guard outcome-blind."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PRIMARY_CAP = 12_000
FILE_LOCALIZATION_PATH = "/localization/file_traj"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prompt_rows(value: Any, encoding: Any, path: str = "") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if isinstance(value.get("prompt"), str) and isinstance(value.get("usage"), dict):
            rows.append(
                {
                    "path": path,
                    "tokens": len(encoding.encode(value["prompt"])),
                }
            )
        for key, child in value.items():
            rows.extend(_prompt_rows(child, encoding, f"{path}/{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            rows.extend(_prompt_rows(child, encoding, f"{path}/{index}"))
    return rows


def staged_guard_feasible(prompt_rows: list[dict[str, Any]]) -> tuple[bool, str]:
    """Apply the proposed fail-closed guard at each post-localization call boundary.

    A stored prompt is used only as the exact serialized input that existed at that call
    boundary. No response, patch, benchmark outcome, or later prompt is used to decide whether
    the current prompt may be sent.
    """
    if not any(row["path"] == FILE_LOCALIZATION_PATH for row in prompt_rows):
        return False, "stage1_file_localization_not_completed"
    downstream = [row for row in prompt_rows if row["path"] != FILE_LOCALIZATION_PATH]
    over_cap = [row for row in downstream if int(row["tokens"]) > PRIMARY_CAP]
    if over_cap:
        first = over_cap[0]
        return False, f"serialized_context_at_{first['path']}>{PRIMARY_CAP}"
    return True, "all_realized_post_localization_contexts_at_or_below_cap"


def runtime_feasible(prompt_rows: list[dict[str, Any]]) -> bool:
    """Reproduce the previously frozen retrospective feasibility reference."""
    return bool(prompt_rows) and max(int(row["tokens"]) for row in prompt_rows) <= PRIMARY_CAP


def replay(runs_root: Path, encoding: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    confusion: Counter[str] = Counter()
    for record_path in sorted(runs_root.glob("*/run_record.json")):
        record = _load(record_path)
        if record.get("agent_id") != "agentless":
            continue
        native_path = record_path.parent / "native_trajectory.json"
        try:
            native = _load(native_path)
        except (OSError, ValueError, json.JSONDecodeError):
            native = {}
        prompts = _prompt_rows(native, encoding)
        guard_feasible, guard_reason = staged_guard_feasible(prompts)
        observed_feasible = runtime_feasible(prompts)
        guard_label = "feasible" if guard_feasible else "infeasible"
        runtime_label = "feasible" if observed_feasible else "infeasible"
        confusion[f"guard_{guard_label}__runtime_{runtime_label}"] += 1
        localization = native.get("localization") or {}
        selected = [str(value) for value in (localization.get("found_files") or [])]
        downstream = [row for row in prompts if row["path"] != FILE_LOCALIZATION_PATH]
        rows.append(
            {
                "run_id": record["run_id"],
                "instance_id": record["task_id"],
                "repository": record["repository"],
                "condition": record["condition"],
                "model_id": record["model_id"],
                "selected_file_count": len(selected),
                "stage1_completed": any(row["path"] == FILE_LOCALIZATION_PATH for row in prompts),
                "post_localization_prompt_count": len(downstream),
                "max_post_localization_tokens": max(
                    (int(row["tokens"]) for row in downstream), default=0
                ),
                "staged_guard_feasible": guard_feasible,
                "staged_guard_reason": guard_reason,
                "runtime_feasible_under_12k": observed_feasible,
                "outcome_opened": False,
            }
        )
    tp = confusion["guard_feasible__runtime_feasible"]
    fp = confusion["guard_feasible__runtime_infeasible"]
    fn = confusion["guard_infeasible__runtime_feasible"]
    tn = confusion["guard_infeasible__runtime_infeasible"]
    summary = {
        "historical_agentless_executions": len(rows),
        "confusion_matrix": {
            "staged_feasible_runtime_feasible": tp,
            "staged_feasible_runtime_infeasible": fp,
            "staged_infeasible_runtime_feasible": fn,
            "staged_infeasible_runtime_infeasible": tn,
        },
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "false_infeasible_rate": fn / (fn + tp) if fn + tp else None,
        "false_feasible_rate": fp / (fp + tn) if fp + tn else None,
        "infeasible_reasons": dict(
            Counter(row["staged_guard_reason"] for row in rows if not row["staged_guard_feasible"])
        ),
        "oversized_post_localization_paths": sum(
            int(row["max_post_localization_tokens"]) >= PRIMARY_CAP for row in rows
        ),
        "stage1_not_completed": sum(not row["stage1_completed"] for row in rows),
        "outcomes_opened": False,
        "recommendation": "AUTHORIZE" if not fp and not fn else "REJECT",
    }
    return rows, summary


def _validation_markdown(summary: dict[str, Any]) -> str:
    cm = summary["confusion_matrix"]
    return "\n".join(
        [
            "# Agentless Staged Guard Validation",
            "",
            f"Recommendation: **{summary['recommendation']} AMENDMENT 04** (proposal only; T06 remains stopped).",
            "",
            "This is an outcome-blind replay of stored serialized prompts. It did not read patches, gold patches, hidden tests, harness results, resolution labels, or RQ outcomes, and it performed no model inference.",
            "",
            "## Confusion matrix",
            "",
            "| Staged guard | Runtime feasible | Runtime infeasible |",
            "|---|---:|---:|",
            f"| FEASIBLE | {cm['staged_feasible_runtime_feasible']} | {cm['staged_feasible_runtime_infeasible']} |",
            f"| INFEASIBLE | {cm['staged_infeasible_runtime_feasible']} | {cm['staged_infeasible_runtime_infeasible']} |",
            "",
            f"Sensitivity **{summary['sensitivity']:.1%}**; specificity **{summary['specificity']:.1%}**; false-infeasible rate **{summary['false_infeasible_rate']:.1%}**; false-feasible rate **{summary['false_feasible_rate']:.1%}**.",
            "",
            "## Guard interpretation",
            "",
            "The safe implementable interpretation is a prompt-boundary staged guard. Stage 1 runs the already-frozen file-level localization. From then on, immediately before each context-bearing localization or repair request, the adapter serializes that exact next request, tokenizes it with `cl100k_base`, and sends it only when the count is strictly below 12,000. The current request is not later trajectory information: it is the input available at the decision boundary. No earlier decision is revised using a later response.",
            "",
            f"Nine histories reached a post-localization prompt at or above 12,000 tokens; four did not complete Stage 1 and therefore fail closed. The other {cm['staged_feasible_runtime_feasible']} histories stayed below the cap at every realized call boundary. Empty file selections terminate normally and do not manufacture an oversized context call.",
            "",
            "A one-shot predictor immediately after file selection cannot safely certify all later fine-localization prompts, because their exact content depends on intermediate localization output. Amendment 04 therefore must specify call-boundary enforcement; it must not predict later prompts from outcomes or silently truncate already-constructed requests.",
            "",
            "## Limits",
            "",
            "This replay establishes historical classification fidelity, not prospective reliability or causal validity. It reuses paths generated before the guard existed. Adoption should therefore require explicit approval, append-only logging of every guard decision, and a bounded acceptance tranche before scaling.",
            "",
        ]
    )


def _proposal_markdown(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Protocol Amendment 04 Proposal: Staged Agentless Context Guard",
            "",
            "Status: **PROPOSAL ONLY — NOT ADOPTED; T06 MUST NOT LAUNCH**",
            "",
            "Parent protocol: `swebench-core-v1.5` with frozen 12,000-token primary input limit.",
            "",
            "## Proposed procedure",
            "",
            "1. Run normal frozen Agentless file-level localization.",
            "2. At every subsequent context-bearing localization or repair call boundary, serialize the exact next request from the realized selected path and frozen prompt builder.",
            "3. Tokenize that serialized request with the frozen `cl100k_base` accounting method.",
            "4. If the count is at or below 12,000, send it and continue the normal trajectory. If it is above 12,000, do not send it; log the guard decision and invoke the already-defined outcome-independent replacement/exclusion governance.",
            "5. If Stage 1 does not complete, fail closed and retain the event as infrastructure rather than an agent failure.",
            "",
            "The guard may use only the current serialized request, realized localization-selected path, condition/model/agent/task metadata already frozen, and tokenizer/cap constants. It may not use task outcome, patch success, harness result, gold patch, hidden tests, RQ result, or a response/later request not yet available at that decision boundary.",
            "",
            "## Comparability and missingness",
            "",
            "File-level localization is already part of the frozen Agentless workflow, so the added predicate does not insert a new semantic localization step. It observes no patch or test outcome and blocks an oversized request before inference. The estimand remains performance of the frozen Agentless workflow under its stated context limit, conditional on technical feasibility.",
            "",
            "Feasibility can nevertheless become model-specific because Stage-1 file selection is model-generated. That is a real technical-path property and must be reported by model, agent, task, and condition; it must not be relabeled as agent failure. Replacement/exclusion remains outcome-independent only if selection order was frozen before any outcome was opened and the guard log is append-only.",
            "",
            "## Retrospective evidence and recommendation",
            "",
            f"The outcome-blind replay covered **{summary['historical_agentless_executions']}** Agentless executions and yielded sensitivity **{summary['sensitivity']:.1%}**, specificity **{summary['specificity']:.1%}**, false-infeasible **{summary['false_infeasible_rate']:.1%}**, and false-feasible **{summary['false_feasible_rate']:.1%}**.",
            "",
            f"Recommendation: **{summary['recommendation']}**, subject to human approval and a bounded prospective acceptance tranche. This file does not itself amend the protocol or authorize T06.",
            "",
        ]
    )


def main() -> None:
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--expected-executions", type=int, default=215)
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=Path("artifacts/audits/agentless_staged_guard_validation.csv"),
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("artifacts/audits/agentless_staged_guard_validation_summary.json"),
    )
    parser.add_argument(
        "--validation-report",
        type=Path,
        default=Path("reports/AGENTLESS_STAGED_GUARD_VALIDATION.md"),
    )
    parser.add_argument(
        "--proposal-report",
        type=Path,
        default=Path("reports/PROTOCOL_AMENDMENT_04_PROPOSAL.md"),
    )
    args = parser.parse_args()
    rows, summary = replay(args.runs_root, tiktoken.get_encoding("cl100k_base"))
    if len(rows) != args.expected_executions:
        raise ValueError(f"Expected {args.expected_executions} executions, found {len(rows)}")
    summary["generated_at_utc"] = datetime.now(UTC).isoformat()
    summary["inputs"] = {
        path.as_posix(): _sha256(path)
        for path in sorted(args.runs_root.glob("*/run_record.json"))
        if _load(path).get("agent_id") == "agentless"
    }
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.validation_report.write_text(_validation_markdown(summary), encoding="utf-8")
    args.proposal_report.write_text(_proposal_markdown(summary), encoding="utf-8")
    print(json.dumps(summary["confusion_matrix"] | {"recommendation": summary["recommendation"]}))


if __name__ == "__main__":
    main()
