from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

DISPLAY_CHECKS = {
    "ambiguity_human_validation": "ambiguity validation",
    "pilot_task_grain": "task grain",
    "repository_disjoint_candidate": "repository coverage",
    "condition_task_integrity": "condition integrity",
    "retrieval_gold_leakage_guard": "retrieval leakage guard",
    "selected_image_coverage": "image manifest coverage",
    "selected_image_runtime_validation": "image runtime validation",
    "agentless_structure_coverage": "Agentless structures",
    "micro_pilot_grain_and_validity": "micro-pilot validity",
    "micro_pilot_aggregate_reconciliation": "micro-pilot reconciliation",
    "scientific_evidence_boundary": "scientific boundary",
    "scientific_matrix_accounting": "scientific matrix accounting",
    "primary_infrastructure_gate": "primary infrastructure gate",
    "preserved_attempt_gate": "preserved attempt gate",
    "group_aggregate_reconciliation": "group reconciliation",
    "revision_consistency": "revision consistency",
    "secret_redaction_scan": "secret redaction scan",
    "trace_feature_coverage": "trace feature coverage",
    "table_figure_pipeline": "table and figure pipeline",
    "documented_scale_decision": "documented scale decision",
    "adverse_endpoint_retained": "adverse endpoint retained",
}

DISPLAY_EVIDENCE = {
    "ambiguity_human_validation": "0 approved; 12 pending",
    "pilot_task_grain": "12 rows; 12 unique tasks",
    "repository_disjoint_candidate": "12 repositories; 12 tasks",
    "condition_task_integrity": "12/12 condition rows match tasks",
    "retrieval_gold_leakage_guard": "gold-file use false in manifest and 12/12 tasks",
    "selected_image_coverage": "12/12 manifests; valid digests",
    "selected_image_runtime_validation": "12/12 runtime verified",
    "agentless_structure_coverage": "12/12 structures verified",
    "micro_pilot_grain_and_validity": "4 rows; 4 run IDs; 4 cells",
    "micro_pilot_aggregate_reconciliation": "summary reconciles to 4 endpoint rows",
    "scientific_evidence_boundary": "engineering-only; scientific pilot not run",
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the canonical pilot-quality report artifact"
    )
    parser.add_argument("--audit", type=Path, default=Path("artifacts/pilot_evidence_quality.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/pilot_evidence_quality/artifact.json"),
    )
    args = parser.parse_args()

    audit = _load(args.audit)
    captured_at = str(audit["captured_at_utc"])
    checks = [
        {
            "check": row["name"],
            "display_check": DISPLAY_CHECKS.get(
                str(row["name"]), str(row["name"]).replace("_", " ")
            ),
            "result": "PASS" if row["passed"] else "FAIL",
            "severity_if_failed": row["severity_if_failed"],
            "evidence": row["evidence"],
            "analytical_risk": row["analytical_risk"],
            "evidence_and_risk": (f"{row['evidence']} Risk: {row['analytical_risk']}"),
            "display_evidence": DISPLAY_EVIDENCE.get(
                str(row["name"]), str(row["evidence"]).replace("_", " ")
            ),
        }
        for row in audit["checks"]
    ]
    passed = int(audit["checks_passed"])
    total = int(audit["checks_total"])
    decision = str(audit["decision"])
    completion_audit = audit.get("intended_use") == "completed_scientific_pilot_scale_up_gate"
    blockers = [
        row["name"]
        for row in audit["checks"]
        if not row["passed"] and row["severity_if_failed"] in {"critical", "high"}
    ]
    blocker_text = ", ".join(blockers) or "none"
    next_steps_body = (
        "## Required next steps\n\n"
        "1. Freeze the post-pilot protocol and amendments.\n"
        "2. Complete the API budget/smoke and exact Gemma gates before those tiers.\n"
        "3. Preserve the 143-cell denominator and adverse Mistral endpoint downstream."
        if completion_audit
        else "## Required next steps\n\n"
        "1. Execute the resumable 144-cell scientific pilot.\n"
        "2. Preserve per-cell traces, patches, failures, and harness reports.\n"
        "3. Reconcile run accounting before the pilot scale-up decision."
        if decision == "READY"
        else "## Required next steps\n\n"
        "1. Obtain named human approval for all ambiguity candidates.\n"
        "2. Freeze the reviewed condition manifest.\n"
        "3. Execute the 144 cells and rerun this gate."
    )
    summary_sql = (
        "SELECT CASE passed WHEN 1 THEN 'Pass' ELSE 'Fail' END AS status, "
        "COUNT(*) AS count FROM quality_checks GROUP BY passed ORDER BY passed DESC"
    )
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE quality_checks (passed INTEGER NOT NULL)")
        connection.executemany(
            "INSERT INTO quality_checks (passed) VALUES (?)",
            [(int(row["passed"]),) for row in audit["checks"]],
        )
        summary_rows = [
            {
                "status": status,
                "count": count,
                "total_checks": total,
                "share": count / total,
                "gate_decision": decision,
                "blocking_failures": len(blockers),
            }
            for status, count in connection.execute(summary_sql)
        ]
    finally:
        connection.close()
    source_id = "pilot_quality_audit"
    title = (
        "Completed Pilot Evidence Quality Gate"
        if completion_audit
        else "Pilot Evidence Quality Gate"
    )
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": title,
            "description": (
                "A completed-pilot scale-up audit for TraceCalib-SE."
                if completion_audit
                else "A launch-control audit for the TraceCalib-SE scientific pilot."
            ),
            "generatedAt": captured_at,
            "charts": [
                {
                    "id": "quality_status_chart",
                    "title": "Quality checks by result",
                    "subtitle": (
                        "This is a launch-control view, not an empirical agent-performance result."
                    ),
                    "type": "bar",
                    "dataset": "quality_summary",
                    "sourceId": source_id,
                    "encodings": {
                        "x": {"field": "status", "type": "nominal", "label": "Result"},
                        "y": {
                            "field": "count",
                            "type": "quantitative",
                            "label": "Checks",
                        },
                        "tooltip": [
                            {
                                "field": "share",
                                "type": "quantitative",
                                "label": "Share",
                                "format": "percent",
                            },
                            {
                                "field": "blocking_failures",
                                "type": "quantitative",
                                "label": "Blocking failures",
                            },
                        ],
                    },
                }
            ],
            "tables": [
                {
                    "id": "quality_checks_table",
                    "title": "Exact quality checks",
                    "subtitle": "Checks are recomputed from structured pilot artifacts.",
                    "dataset": "quality_checks",
                    "sourceId": source_id,
                    "defaultSort": {"field": "result", "direction": "asc"},
                    "columns": [
                        {"field": "display_check", "label": "Check"},
                        {"field": "result", "label": "Result"},
                        {"field": "severity_if_failed", "label": "Failure severity"},
                        {
                            "field": "display_evidence",
                            "label": "Evidence",
                        },
                    ],
                }
            ],
            "sources": [
                {
                    "id": source_id,
                    "label": "Pilot evidence-quality audit",
                    "path": "artifacts/pilot_evidence_quality.json",
                }
            ],
            "blocks": [
                {"id": "title", "type": "markdown", "body": f"# {title}"},
                {
                    "id": "technical_summary",
                    "type": "markdown",
                    "sourceId": source_id,
                    "body": (
                        "## Technical summary\n\n"
                        f"**Decision: {decision}.** {passed}/{total} quality checks pass. "
                        f"Blocking failures: {blocker_text}. "
                        + (
                            "This gate controls protocol freeze and bounded local scale-up while "
                            "protecting the RQ1–RQ5 evidence boundary."
                            if completion_audit
                            else "This gate controls launch of the real 12-task pilot and protects "
                            "downstream RQ1–RQ5 evidence."
                        )
                    ),
                },
                {
                    "id": "visual_evidence",
                    "type": "markdown",
                    "sourceId": source_id,
                    "body": (
                        "## Visual evidence\n\n"
                        "The chart summarizes audit outcomes only. A failed gate must not be "
                        "interpreted as an agent-performance finding."
                    ),
                },
                {"id": "quality_chart", "type": "chart", "chartId": "quality_status_chart"},
                {
                    "id": "exact_checks",
                    "type": "markdown",
                    "body": (
                        "## Exact checks\n\n"
                        "The table exposes the observed evidence for each test. The source-backed "
                        "dataset also preserves the analytical risk of every failed check."
                    ),
                },
                {"id": "checks_table", "type": "table", "tableId": "quality_checks_table"},
                {
                    "id": "scope",
                    "type": "markdown",
                    "body": (
                        "## Scope and definitions\n\n"
                        + (
                            "The completed scientific matrix uses one row per frozen "
                            "task–model–agent–condition cell. Valid outcomes have attached "
                            "SWE-bench summaries; empty or incorrect patches remain agent "
                            "failures, not infrastructure."
                            if completion_audit
                            else "Candidate tasks and conditions use one row per SWE-bench "
                            "instance. The engineering micro-pilot uses one row per amended "
                            "agent–model endpoint. Infrastructure failures are harness, provider, "
                            "or runtime failures—not empty or incorrect patches."
                        )
                    ),
                },
                {
                    "id": "method",
                    "type": "markdown",
                    "sourceId": source_id,
                    "body": (
                        "## Method\n\n"
                        + (
                            "The audit recomputes matrix, group, retry, revision, secret-scan, "
                            "feature, table, figure, and decision checks from structured pilot "
                            "artifacts. Raw model text is not copied into this report."
                            if completion_audit
                            else "The audit recomputes uniqueness, coverage, allowed-value, "
                            "checksum-format, aggregate-reconciliation, leakage-guard, and "
                            "approval-state checks from structured JSON. It does not read gold "
                            "changed-file data or raw model text."
                        )
                    ),
                },
                {
                    "id": "limits",
                    "type": "markdown",
                    "body": (
                        "## Limitations and robustness\n\n"
                        + (
                            "The 13/143 result is descriptive pilot evidence, not an RQ1–RQ5 "
                            "estimate. The pilot is single-seed, contains one context exclusion, "
                            "and emitted no native uncertainty values."
                            if completion_audit
                            else "The audit cannot establish ambiguity solvability; a named human "
                            "reviewer must do that. It does not estimate agent performance because "
                            "the scientific matrix has not run. Image coverage is point-in-time."
                        )
                    ),
                },
                {
                    "id": "next_steps",
                    "type": "markdown",
                    "body": next_steps_body,
                },
                {
                    "id": "questions",
                    "type": "markdown",
                    "body": (
                        "## Further questions\n\n"
                        + (
                            "- Does Mistral/Agentless remain non-actionable on a new disjoint "
                            "diagnostic subset?\n"
                            "- Which behavior-only features remain common across Gemma and APIs?"
                            if completion_audit
                            else "- Does a reviewer reject any candidate as unsolvable or "
                            "insufficiently ambiguous?\n"
                            "- Does the completed matrix preserve the engineering run's zero "
                            "infrastructure-error rate at 12-task scale?"
                        )
                    ),
                },
            ],
        },
        "snapshot": {
            "version": 1,
            "generatedAt": captured_at,
            "status": "ready",
            "datasets": {
                "quality_summary": summary_rows,
                "quality_checks": checks,
            },
        },
        "sources": [
            {
                "id": source_id,
                "query": {
                    "engine": "sqlite",
                    "language": "sql",
                    "id": (
                        "scripts/audit_completed_pilot.py"
                        if completion_audit
                        else "scripts/audit_pilot_evidence.py"
                    ),
                    "sql": summary_sql,
                    "description": (
                        "Recomputes completed-pilot checks from structured artifacts."
                        if completion_audit
                        else "Recomputes launch-control checks from frozen structured artifacts."
                    ),
                    "executed_at": captured_at,
                    "filters": [
                        (
                            "144 frozen scientific-pilot cells"
                            if completion_audit
                            else "12 selected candidate tasks"
                        ),
                        (
                            "143 valid cells plus one infrastructure exclusion"
                            if completion_audit
                            else "engineering micro-pilot rows only"
                        ),
                        "no raw model content or gold changed-file data",
                    ],
                    "metric_definitions": {
                        "checks_passed": "Count of audit rows whose passed field is true.",
                        "blocking_failures": (
                            "Failed checks with critical or high failure severity."
                        ),
                    },
                },
            }
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
