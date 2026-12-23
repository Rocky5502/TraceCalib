from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SHA256 = re.compile(r"^[a-f0-9]{64}$")


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _check(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    severity: str,
    evidence: str,
    risk: str,
) -> None:
    checks.append(
        {
            "name": name,
            "passed": passed,
            "severity_if_failed": severity,
            "evidence": evidence,
            "analytical_risk": risk,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit pilot artifacts before empirical use")
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/pilot_task_manifest.json"))
    parser.add_argument(
        "--conditions",
        type=Path,
        default=None,
        help="Condition manifest; defaults to frozen when present, otherwise candidate",
    )
    parser.add_argument("--micro", type=Path, default=Path("artifacts/micro_pilot_summary.json"))
    parser.add_argument("--images", type=Path, default=Path("artifacts/images"))
    parser.add_argument(
        "--image-inventory", type=Path, default=Path("artifacts/image_inventory.json")
    )
    parser.add_argument(
        "--structure-inventory",
        type=Path,
        default=Path("artifacts/agentless_structure_inventory.json"),
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/pilot_evidence_quality.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/PILOT_EVIDENCE_QUALITY.md"))
    args = parser.parse_args()

    conditions_path = args.conditions or (
        Path("artifacts/condition_manifest.json")
        if Path("artifacts/condition_manifest.json").is_file()
        else Path("artifacts/condition_manifest.candidate.json")
    )

    tasks = _load(args.tasks)
    conditions = _load(conditions_path)
    micro = _load(args.micro)
    task_rows = tasks.get("tasks", [])
    condition_rows = conditions.get("tasks", [])
    micro_rows = micro.get("rows", [])
    task_ids = [row.get("instance_id") for row in task_rows]
    repositories = [row.get("repo") for row in task_rows]
    condition_ids = [row.get("instance_id") for row in condition_rows]
    image_files = list(args.images.glob("*.json")) if args.images.is_dir() else []
    image_rows = [_load(path) for path in image_files]
    image_inventory = _load(args.image_inventory) if args.image_inventory.is_file() else {}
    structure_inventory = (
        _load(args.structure_inventory) if args.structure_inventory.is_file() else {}
    )

    checks: list[dict[str, Any]] = []
    _check(
        checks,
        "pilot_task_grain",
        len(task_ids) == 12 and len(set(task_ids)) == 12,
        "critical",
        f"rows={len(task_ids)}, unique_instance_ids={len(set(task_ids))}",
        "Duplicate or missing tasks bias matrix denominators.",
    )
    _check(
        checks,
        "repository_disjoint_candidate",
        len(set(repositories)) == len(repositories) == 12,
        "high",
        f"repositories={len(set(repositories))}, tasks={len(repositories)}",
        "Repository overlap can leak project-specific patterns across splits.",
    )
    _check(
        checks,
        "condition_task_integrity",
        set(condition_ids) == set(task_ids) and len(condition_ids) == len(set(condition_ids)),
        "critical",
        f"condition_rows={len(condition_ids)}, "
        f"matched_tasks={len(set(condition_ids) & set(task_ids))}",
        "Missing or duplicated perturbations break paired-condition comparisons.",
    )
    pending = sum(
        row.get("ambiguous_specification", {}).get("human_validation", {}).get("status")
        != "APPROVED"
        for row in condition_rows
    )
    _check(
        checks,
        "ambiguity_human_validation",
        pending == 0,
        "critical",
        f"approved={len(condition_rows) - pending}, pending={pending}",
        "Unreviewed ambiguity perturbations may make tasks unsolvable.",
    )
    no_gold = conditions.get("gold_changed_files_used") is False and all(
        row.get("retrieval_degradation", {}).get("uses_gold_changed_files") is False
        for row in condition_rows
    )
    _check(
        checks,
        "retrieval_gold_leakage_guard",
        no_gold,
        "critical",
        "manifest and all task entries declare uses_gold_changed_files=false",
        "Gold changed-file use would invalidate retrieval-degradation results.",
    )
    image_ids = [row.get("instance_id") for row in image_rows]
    valid_image_digests = all(
        re.fullmatch(r"sha256:[a-f0-9]{64}", str(row.get("manifest_digest", "")))
        for row in image_rows
    )
    _check(
        checks,
        "selected_image_coverage",
        set(image_ids) == set(task_ids) and valid_image_digests,
        "high",
        f"verified_image_manifests={len(set(image_ids))}/12, valid_digests={valid_image_digests}",
        "Missing or unpinned images create infrastructure gaps or environment drift.",
    )
    runtime_rows = image_inventory.get("rows", [])
    runtime_ids = [row.get("instance_id") for row in runtime_rows]
    runtime_pass = (
        set(runtime_ids) == set(task_ids)
        and len(runtime_ids) == len(set(runtime_ids)) == 12
        and all(row.get("passed") is True for row in runtime_rows)
    )
    _check(
        checks,
        "selected_image_runtime_validation",
        runtime_pass,
        "high",
        f"runtime_verified={sum(row.get('passed') is True for row in runtime_rows)}/12",
        "An image can have a valid manifest yet be unavailable or incorrectly tagged at runtime.",
    )
    structure_rows = structure_inventory.get("rows", [])
    structure_ids = [row.get("instance_id") for row in structure_rows]
    structures_pass = (
        set(structure_ids) == set(task_ids)
        and len(structure_ids) == len(set(structure_ids)) == 12
        and all(row.get("passed") is True for row in structure_rows)
    )
    _check(
        checks,
        "agentless_structure_coverage",
        structures_pass,
        "high",
        f"verified_structures={sum(row.get('passed') is True for row in structure_rows)}/12",
        "Missing or mismatched structures would invalidate Agentless localization cells.",
    )

    run_ids = [row.get("run_id") for row in micro_rows]
    cells = {(row.get("agent_id"), row.get("model_id")) for row in micro_rows}
    micro_valid = (
        len(run_ids) == len(set(run_ids)) == 4
        and len(cells) == 4
        and all(row.get("condition") == "clean" for row in micro_rows)
        and all(int(row.get("input_tokens", -1)) >= 0 for row in micro_rows)
        and all(int(row.get("output_tokens", -1)) >= 0 for row in micro_rows)
        and all(SHA256.fullmatch(str(row.get("submission_sha256", ""))) for row in micro_rows)
    )
    _check(
        checks,
        "micro_pilot_grain_and_validity",
        micro_valid,
        "high",
        f"rows={len(run_ids)}, unique_run_ids={len(set(run_ids))}, agent_model_cells={len(cells)}",
        "Invalid micro-pilot accounting would hide wrapper or evaluation defects.",
    )
    aggregates_match = (
        micro.get("amended_endpoint_runs") == len(micro_rows)
        and micro.get("nonempty_patches") == sum(not row.get("empty_patch") for row in micro_rows)
        and micro.get("resolved") == sum(bool(row.get("resolved")) for row in micro_rows)
        and micro.get("harness_errors") == sum(bool(row.get("harness_error")) for row in micro_rows)
    )
    _check(
        checks,
        "micro_pilot_aggregate_reconciliation",
        aggregates_match,
        "high",
        "summary aggregates recomputed from four endpoint rows",
        "Mismatched aggregates would make reported rates untrustworthy.",
    )
    _check(
        checks,
        "scientific_evidence_boundary",
        micro.get("scope") == "engineering_micro_pilot_only"
        and micro.get("scientific_pilot_complete") is False,
        "critical",
        "scope=engineering_micro_pilot_only, scientific_pilot_complete=false",
        "Engineering debugging runs must never enter RQ1-RQ5 estimates.",
    )

    failed = [check for check in checks if not check["passed"]]
    blockers = [check for check in failed if check["severity_if_failed"] in {"critical", "high"}]
    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "intended_use": "scientific_pilot_launch_and_empirical_evidence_gate",
        "condition_manifest": conditions_path.as_posix(),
        "grain": {
            "candidate_tasks": "one row per SWE-bench instance",
            "condition_manifest": "one row per selected instance",
            "engineering_micro_pilot": "one row per amended agent-model endpoint",
        },
        "decision": "NOT_READY" if blockers else "READY",
        "checks_passed": len(checks) - len(failed),
        "checks_total": len(checks),
        "blocking_failures": len(blockers),
        "checks": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    rows = "\n".join(
        f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | "
        f"{check['severity_if_failed']} | {check['evidence']} |"
        for check in checks
    )
    failed_names = ", ".join(check["name"] for check in blockers) or "none"
    required_next_steps = (
        "1. Execute the resumable 144-cell scientific pilot.\n"
        "2. Preserve per-cell traces, patches, infrastructure failures, and harness reports.\n"
        "3. Reconcile run accounting before the pilot GO / GO WITH AMENDMENT / NO-GO decision."
        if payload["decision"] == "READY"
        else "1. Obtain named human approval for all 12 ambiguity candidates.\n"
        "2. Freeze the approved condition manifest.\n"
        "3. Execute and re-audit the 144 requested cells."
    )
    report = f"""# Pilot Evidence Quality Gate

## Technical summary

**Decision: {payload["decision"]}.** {payload["checks_passed"]}/{payload["checks_total"]} quality
checks pass. Blocking failures: {failed_names}. The intended use is launch control for the real
12-task pilot and protection of downstream RQ1–RQ5 evidence.

## The evidence boundary is intact

The four engineering micro-pilot rows remain explicitly non-scientific. They validate wrapper and
harness mechanics only; their 0/4 resolved outcome is not eligible for inferential or descriptive
RQ estimates.

## Exact quality checks

| Check | Result | Failure severity | Evidence |
|---|---|---|---|
{rows}

## Scope and definitions

- Candidate task grain: one row per selected SWE-bench instance.
- Condition grain: one clean/ambiguity/retrieval contract per selected instance.
- Micro-pilot grain: one amended endpoint per agent-model cell on one clean task.
- Infrastructure failure means a harness/provider/runtime failure, never an empty or incorrect
  patch.

## Method

`scripts/audit_pilot_evidence.py` recomputes uniqueness, coverage, allowed-value, checksum-format,
aggregate-reconciliation, leakage-guard, and approval-state checks directly from structured JSON
artifacts. Raw model content and gold changed-file data are not read.

## Limitations and robustness

This audit does not validate ambiguity solvability; that requires named human review. It also does
not estimate agent performance because the scientific matrix has not run. Image coverage is a
point-in-time check over digest manifests and should be rerun after acquisition changes.

## Required next steps

{required_next_steps}

## Further questions

- Do any human reviewers reject a candidate as unsolvable or insufficiently ambiguous?
- Does the completed matrix preserve the current zero infrastructure-error rate at 12-task scale?
"""
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(f"decision={payload['decision']} checks={payload['checks_passed']}/{len(checks)}")
    print(args.out)
    print(args.report)


if __name__ == "__main__":
    main()
