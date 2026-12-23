"""Audit and pin the untouched CloudRouter suffix without authorizing execution."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from scripts import audit_rq5_cloudrouter_tranche as auditor
from scripts import rq5_cloudrouter_agent_wiring as wiring
from scripts import run_rq5_cloudrouter_tranche as tranche
from scripts.prepare_rq5_cloudrouter_tranche import write_new
from scripts.rq5_cloudrouter_budget import BudgetStop, RateCeiling

SOURCE_AUDIT = Path("artifacts/analysis/rq5_api/cloudrouter_tranche01_stop_audit.20261215.json")


def prepare() -> dict:
    if wiring.TRANSPORT != "windows_https_recovery_v1":
        raise BudgetStop("Load the original Windows transport recovery scope")
    historical, historical_sha = tranche.read(SOURCE_AUDIT)
    ledger_sha = tranche.digest(tranche.LEDGER)
    observed = auditor.audit()
    if historical != observed or observed["status"] != "HALTED_UNSETTLED":
        raise BudgetStop("Current receipts or dispositions differ from the historical stop")
    selection, authorization, auth_sha = wiring.load_authorized_scope()
    plan, _ = tranche.verify_preparation(selection, authorization, observed["dry_plan_sha256"])
    pending_ids = [cell["run_id"] for cell in observed["cells"] if not cell["claimed"]]
    if len(pending_ids) != 10 or observed["accepted"] != 13 or observed["claimed_unscored"] != 1:
        raise BudgetStop("Unexpected cell census for this recovery")
    pending_set = set(pending_ids)
    problem, = observed["unsettled_attempts"]
    with closing(sqlite3.connect(tranche.LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        requested = {row[0] for row in db.execute("SELECT DISTINCT run_id FROM attempts")}
        failed, = db.execute(
            """SELECT id, model, started_utc, http_status, latency_ms, request_sha256,
                      response_sha256, reserved_microcredits
               FROM attempts WHERE status = 'unsettled' AND run_id = ?""",
            (problem["run_id"],),
        ).fetchall()
        cap, = db.execute("SELECT cap FROM scope").fetchone()
    if (
        pending_set & requested
        or any((tranche.RUNS / run_id).exists() for run_id in pending_ids)
        or tranche.digest(tranche.LEDGER) != ledger_sha
    ):
        raise BudgetStop("Pending cells must have no attempt or working directory")

    rates = authorization["public_rate_ceilings"]
    models = {cell["model_id"] for cell in observed["cells"] if cell["run_id"] in pending_set}
    next_reservations = {
        model: RateCeiling(
            rates[model]["prompt_token_limit"], Decimal(rates[model]["input_per_million"]),
            Decimal(rates[model]["output_per_million"]), Decimal(rates[model]["per_request"]),
        ).upper_charge(rates[model]["prompt_token_limit"], 1024)
        for model in sorted(models)
    }
    exposure = observed["charge_upper_bound_microcredits_including_prior_usage"]
    room = cap - exposure
    if max(next_reservations.values()) > room:
        raise BudgetStop("Current cap cannot admit the largest next request")

    return {
        "schema_version": 1,
        "status": "PREPARED_PENDING_RECOVERY_AUTHORIZATION",
        "live_execution_authorized": False,
        "original_authorization_sha256": auth_sha,
        "original_plan_sha256": observed["dry_plan_sha256"],
        "original_stop_audit_sha256": historical_sha,
        "original_ledger_sha256": ledger_sha,
        "accepted_receipts": {
            cell["run_id"]: cell["scoring_receipt_sha256"]
            for cell in observed["cells"] if cell["scoring_receipt_sha256"] is not None
        },
        "unscored_cell": problem | {
            "attempt_id": failed[0], "model_id": failed[1], "started_utc": failed[2],
            "http_status": failed[3], "latency_ms": failed[4], "request_sha256": failed[5],
            "response_sha256": failed[6], "reserved_microcredits": failed[7],
            "proposed_disposition": "TECHNICAL_EXCLUSION_KEEP_FULL_RESERVATION",
        },
        "pending_commands": [cell for cell in plan["cells"] if cell["run_id"] in pending_set],
        "hard_cap_microcredits": cap,
        "prior_exposure_with_unsettled_fully_reserved_microcredits": exposure,
        "remaining_headroom_microcredits": room,
        "next_request_reserve_by_model_microcredits": next_reservations,
        "whole_suffix_cost_guaranteed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        candidate = prepare()
    except BudgetStop as exc:
        raise SystemExit(str(exc)) from None
    print(write_new(args.out, candidate))


if __name__ == "__main__":
    main()
