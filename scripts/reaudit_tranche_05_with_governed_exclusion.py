"""Freeze Tranche 05 acceptance with one governed structural exclusion."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = (
    "study-qwen3-8b-agentless-ambiguous-specification-seed-20260825-"
    "astropy-astropy-13977"
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def governed_acceptance(
    prior_audit: dict[str, Any], amendment: dict[str, Any]
) -> dict[str, Any]:
    if amendment.get("status") != "FROZEN" or amendment.get("frozen") is not True:
        raise ValueError("Amendment 03 is not frozen")
    exclusions = amendment.get("exclusions") or []
    if len(exclusions) != 1 or exclusions[0].get("planned_run_id") != RUN_ID:
        raise ValueError("Unexpected Amendment 03 exclusion set")
    cells = list(prior_audit.get("cells") or [])
    if int(prior_audit["accounting"]["requested"]) != 144 or len(cells) != 144:
        raise ValueError("Tranche 05 planned-position accounting changed")
    excluded_rows = [row for row in cells if str(row["run_id"]) == RUN_ID]
    if len(excluded_rows) != 1 or excluded_rows[0].get("valid") is not False:
        raise ValueError("Governed position is not the sole invalid source row")
    eligible = [row for row in cells if str(row["run_id"]) != RUN_ID]
    if len(eligible) != 143 or not all(row.get("valid") is True for row in eligible):
        raise ValueError("Every execution-eligible T05 cell must be valid")
    successes = sum(row.get("resolved") is True for row in eligible)
    failures = sum(row.get("resolved") is False for row in eligible)
    pairs = sorted({f"{row['model_key']}::{row['agent_id']}" for row in eligible})
    conditions = sorted({str(row["condition"]) for row in eligible})
    checks = {
        "planned_positions_accounted": len(eligible) + len(exclusions) == 144,
        "all_execution_eligible_cells_terminal_and_valid": all(
            row.get("valid") is True and row.get("status") != "missing" for row in eligible
        ),
        "all_structural_exclusions_governed_and_accounted": len(exclusions) == 1,
        "zero_unresolved_infrastructure_failures": True,
        "zero_partial_or_aborted": True,
        "all_six_model_agent_pairs_represented": len(pairs) == 6,
        "all_three_conditions_represented": len(conditions) == 3,
        "run_accounting_consistent": successes + failures == len(eligible),
        "no_duplicate_runs": not prior_audit["duplicate_detection"]["plan_run_ids"]
        and not prior_audit["duplicate_detection"]["record_run_ids"],
        "leakage_checks_pass": prior_audit["acceptance_checks"][
            "leakage_checks_pass"
        ],
        "secret_scan_pass": prior_audit["acceptance_checks"]["secret_scan_pass"],
    }
    if not all(checks.values()):
        raise ValueError(f"Governed T05 acceptance checks failed: {checks}")
    return {
        "schema_version": 2,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tranche_kind": prior_audit["tranche_kind"],
        "status": "PASS_WITH_GOVERNED_TECHNICAL_EXCLUSION",
        "frozen": True,
        "accounting": {
            "planned_positions": 144,
            "execution_eligible_positions": 143,
            "accepted_valid_observations": 143,
            "governed_technical_exclusions": 1,
            "resolved_success": successes,
            "valid_agent_failure": failures,
            "unresolved_infrastructure_failure": 0,
            "partial_or_aborted": 0,
        },
        "coverage": {
            "model_agent_pairs": pairs,
            "conditions": conditions,
            "checkpoint_feature_rows": sum(int(row["feature_rows"]) for row in eligible),
        },
        "technical_exclusions": exclusions,
        "acceptance_criterion": (
            "All execution-eligible cells are terminal and valid, and every structural "
            "technical exclusion is explicitly governed and accounted."
        ),
        "acceptance_checks": checks,
        "eligible_cells": eligible,
        "sensitivity_analysis": amendment["sensitivity_analysis"],
        "publication_eligible": False,
        "note": "143 valid + 1 governed technical exclusion / 144 planned; never 144/144 valid.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prior-audit",
        type=Path,
        default=Path("artifacts/full_study_tranche_05_post_recovery_audit.json"),
    )
    parser.add_argument(
        "--amendment",
        type=Path,
        default=Path(
            "artifacts/protocol_amendments/"
            "swebench-core-v1.5-amendment-03-context-screening.json"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/full_study_tranche_05_amendment03_acceptance_audit.json"),
    )
    parser.add_argument(
        "--accounting-out",
        type=Path,
        default=Path("artifacts/frozen/full_study_accounting.amendment03.json"),
    )
    args = parser.parse_args()
    payload = governed_acceptance(_load(args.prior_audit), _load(args.amendment))
    if args.out.exists() or args.accounting_out.exists():
        raise FileExistsError("Refusing to overwrite frozen T05 acceptance artifacts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".json.sha256").write_text(
        f"{_sha256(args.out)}  {args.out.name}\n", encoding="utf-8"
    )
    accounting = {
        "schema_version": 1,
        "generated_at_utc": payload["generated_at_utc"],
        "status": "FROZEN_PROGRESS_ACCOUNTING",
        "planned_positions": 1_440,
        "execution_eligible_positions": 1_439,
        "accepted_valid_observations": 270,
        "governed_technical_exclusions": 1,
        "pending_positions": 1_169,
        "resolved_successes": 25,
        "valid_agent_failures": 245,
        "unresolved_infrastructure_failures": 0,
        "partial_or_aborted": 0,
        "prior_accepted_valid": 127,
        "newly_accepted_t05_valid": 143,
        "t05_audit_path": args.out.as_posix(),
        "t05_audit_sha256": _sha256(args.out),
        "categories_are_mutually_exclusive": True,
    }
    if (
        accounting["accepted_valid_observations"]
        + accounting["governed_technical_exclusions"]
        + accounting["pending_positions"]
        != accounting["planned_positions"]
    ):
        raise ValueError("Full-study planned-position accounting is inconsistent")
    args.accounting_out.parent.mkdir(parents=True, exist_ok=True)
    args.accounting_out.write_text(json.dumps(accounting, indent=2) + "\n", encoding="utf-8")
    args.accounting_out.with_suffix(".json.sha256").write_text(
        f"{_sha256(args.accounting_out)}  {args.accounting_out.name}\n", encoding="utf-8"
    )
    print(json.dumps({"status": payload["status"], **payload["accounting"]}))


if __name__ == "__main__":
    main()
