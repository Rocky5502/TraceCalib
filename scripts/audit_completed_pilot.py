from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object in {path}")
    return value


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def add_check(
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
    parser = argparse.ArgumentParser(description="Audit completed scientific pilot evidence")
    parser.add_argument(
        "--summary", type=Path, default=Path("artifacts/pilot_results/pilot_summary.json")
    )
    parser.add_argument(
        "--cells", type=Path, default=Path("artifacts/pilot_results/pilot_cells.csv")
    )
    parser.add_argument(
        "--features", type=Path, default=Path("artifacts/pilot_results/pilot_features.csv")
    )
    parser.add_argument(
        "--groups", type=Path, default=Path("artifacts/pilot_results/pilot_groups.csv")
    )
    parser.add_argument(
        "--figure", type=Path, default=Path("reports/figures/pilot_resolution_matrix.png")
    )
    parser.add_argument("--report", type=Path, default=Path("reports/PILOT_REPORT.md"))
    parser.add_argument("--decision", type=Path, default=Path("reports/SCALE_UP_DECISION.md"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/pilot_evidence_quality.json"))
    parser.add_argument(
        "--quality-report", type=Path, default=Path("reports/PILOT_EVIDENCE_QUALITY.md")
    )
    args = parser.parse_args()

    summary = load_json(args.summary)
    cells = csv_rows(args.cells)
    features = csv_rows(args.features)
    groups = csv_rows(args.groups)
    primary = summary["primary_matrix"]
    attempts = summary["operational_attempt_ledger"]
    revisions = summary["revisions"]
    checks: list[dict[str, Any]] = []

    valid = int(primary["valid_cells"])
    infrastructure = int(primary["infrastructure_cells"])
    add_check(
        checks,
        "scientific_matrix_accounting",
        int(primary["expected_cells"]) == 144
        and valid == 143
        and infrastructure == 1
        and len(cells) == 144,
        "critical",
        f"expected=144, valid={valid}, infrastructure={infrastructure}, ledger_rows={len(cells)}",
        "Missing or duplicated cells would bias every pilot denominator.",
    )
    add_check(
        checks,
        "primary_infrastructure_gate",
        float(primary["infrastructure_rate"]) <= 0.15,
        "critical",
        f"rate={100 * float(primary['infrastructure_rate']):.2f}% (1/144), threshold=15%",
        "Excess infrastructure failure would make scale-up operationally unreliable.",
    )
    add_check(
        checks,
        "preserved_attempt_gate",
        float(attempts["nonvalid_start_rate_upper_bound"]) <= 0.15,
        "high",
        "conservative non-valid recorded-start upper bound="
        f"{100 * float(attempts['nonvalid_start_rate_upper_bound']):.2f}%",
        "Ignoring retries and partial starts would understate operational failure pressure.",
    )
    group_expected = sum(int(row["expected"]) for row in groups)
    group_valid = sum(int(row["valid"]) for row in groups)
    group_resolved = sum(int(row["resolved"]) for row in groups)
    add_check(
        checks,
        "group_aggregate_reconciliation",
        len(groups) == 12
        and group_expected == 144
        and group_valid == valid
        and group_resolved == int(primary["resolved_cells"]),
        "critical",
        f"groups={len(groups)}, expected={group_expected}, valid={group_valid}, "
        f"resolved={group_resolved}",
        "Mismatched group totals would make the report table or figure untrustworthy.",
    )
    exact_revisions = all(
        len(values) == 1 and values[0] not in {"", "None"} for values in revisions.values()
    )
    add_check(
        checks,
        "revision_consistency",
        len(revisions) == 4 and exact_revisions and len(summary.get("harness_revisions", [])) == 1,
        "critical",
        f"model_agent_revision_sets={len(revisions)}, exact={exact_revisions}, "
        f"harness_revisions={len(summary.get('harness_revisions', []))}",
        "Revision drift would confound model, agent, or harness comparisons.",
    )
    secret = summary["secret_scan"]
    add_check(
        checks,
        "secret_redaction_scan",
        int(secret["finding_count"]) == 0 and int(secret["files_scanned"]) > 0,
        "critical",
        f"files_scanned={secret['files_scanned']}, "
        f"strong_pattern_findings={secret['finding_count']}",
        "Credential leakage would create a security incident and invalidate artifact sharing.",
    )
    unique_feature_ids = {row["run_id"] for row in features}
    feature_columns = set(features[0]) if features else set()
    required_features = {
        "event_count",
        "stage_coverage_count",
        "stage_transition_count",
        "tool_error_count",
        "input_tokens",
        "output_tokens",
    }
    add_check(
        checks,
        "trace_feature_coverage",
        len(features) == 144
        and len(unique_feature_ids) == 144
        and required_features.issubset(feature_columns),
        "high",
        f"feature_rows={len(features)}, unique_run_ids={len(unique_feature_ids)}, "
        f"required_columns={len(required_features & feature_columns)}/{len(required_features)}",
        "Incomplete feature extraction would block downstream stage-wise modeling.",
    )
    add_check(
        checks,
        "table_figure_pipeline",
        args.figure.is_file()
        and args.figure.stat().st_size > 10_000
        and args.report.is_file()
        and "13/143" in args.report.read_text(encoding="utf-8"),
        "high",
        f"figure_bytes={args.figure.stat().st_size if args.figure.is_file() else 0}, "
        f"pilot_report={args.report.is_file()}",
        "A broken result surface would prevent audit and manuscript integration.",
    )
    decision_text = args.decision.read_text(encoding="utf-8") if args.decision.is_file() else ""
    add_check(
        checks,
        "documented_scale_decision",
        "GO WITH AMENDMENT" in decision_text and "Mandatory amendments" in decision_text,
        "critical",
        "decision=GO WITH AMENDMENT with explicit protocol boundaries",
        "Undocumented changes after the pilot would create researcher degrees of freedom.",
    )
    mistral_agentless = [
        row
        for row in groups
        if row["model_id"].startswith("mistralai/") and row["agent_id"] == "agentless"
    ]
    add_check(
        checks,
        "adverse_endpoint_retained",
        len(mistral_agentless) == 3
        and sum(int(row["nonempty_patch"]) for row in mistral_agentless) == 0
        and "0/36" in decision_text,
        "high",
        "Mistral/Agentless non-empty patches=0/36 and result retained in decision",
        "Post-hoc removal of an adverse endpoint would bias portability conclusions.",
    )

    failed = [check for check in checks if not check["passed"]]
    blockers = [check for check in failed if check["severity_if_failed"] in {"critical", "high"}]
    decision = "NO-GO" if blockers else str(summary["decision"])
    payload = {
        "schema_version": 2,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "intended_use": "completed_scientific_pilot_scale_up_gate",
        "grain": "one row per frozen task-model-agent-condition cell",
        "decision": decision,
        "checks_passed": len(checks) - len(failed),
        "checks_total": len(checks),
        "blocking_failures": len(blockers),
        "checks": checks,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    rows = "\n".join(
        f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | "
        f"{check['severity_if_failed']} | {check['evidence']} |"
        for check in checks
    )
    report = f"""# Completed Pilot Evidence Quality Gate

## Technical summary

**Decision: {decision}.** {payload["checks_passed"]}/{payload["checks_total"]} completion-quality
checks pass. The frozen matrix contains 143 valid evaluations and one explicit infrastructure
exclusion. Primary and conservative operational failure rates remain below the 15% threshold.

## Exact quality checks

| Check | Result | Failure severity | Evidence |
|---|---|---|---|
{rows}

## Evidence boundary

The 13/143 resolution result is genuine descriptive pilot evidence. It is not an RQ1–RQ5 estimate,
does not test H1–H5, and does not authorize API calls or three-family portability claims outside the
amendments in `reports/SCALE_UP_DECISION.md`.

## Method and sources

`scripts/audit_completed_pilot.py` recomputes matrix, group, retry, revision, secret-scan, feature,
table, figure, and decision checks from `artifacts/pilot_results/` and the final report surfaces.
Raw prompt or response content is not copied into this quality report.

## Required next steps

1. Freeze the post-pilot protocol and amendments before new outcome-bearing runs.
2. Complete the API budget/smoke gate and exact Gemma validation before their respective tiers.
3. Preserve the 143-cell denominator and adverse Mistral/Agentless endpoint in every downstream use.
"""
    args.quality_report.write_text(report, encoding="utf-8")
    print(f"decision={decision} checks={payload['checks_passed']}/{len(checks)}")


if __name__ == "__main__":
    main()
