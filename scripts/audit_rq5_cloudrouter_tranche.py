"""Summarize the CloudRouter ledger without executing agents or provider requests."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from scripts import rq5_cloudrouter_agent_wiring as wiring
from scripts import run_rq5_cloudrouter_tranche as tranche
from scripts.rq5_cloudrouter_budget import BudgetStop

CONDITIONS = ("clean", "retrieval_degradation", "ambiguous_specification")
AGENTS = {"agentless": "Agentless", "mini_swe_agent": "Mini-SWE"}


def audit() -> dict:
    selection, authorization, authorization_sha = wiring.load_authorized_scope()
    plan_sha = authorization["prepared_plan_sha256"]
    plan, _ = tranche.verify_preparation(selection, authorization, plan_sha)
    wiring.verify_live_check(authorization_sha)
    cells = []
    with closing(sqlite3.connect(tranche.LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for cell in selection["cells"]:
            run_id = cell["run_id"]
            receipt = tranche.RUNS / run_id / "offline_evaluation/receipt.json"
            requested = (tranche.CLAIMS / f"{run_id}.json").is_file()
            disposition = None
            receipt_sha = None
            if receipt.is_file() and tranche.read(receipt)[0]["disposition"] in tranche.ACCEPTED:
                claim, _ = tranche.read(tranche.CLAIMS / f"{run_id}.json")
                if (claim.get("authorization_sha256"), claim.get("run_id")) != (
                    authorization_sha, run_id,
                ):
                    raise BudgetStop("Receipt has no matching frozen claim")
                disposition = tranche.verify_receipt(cell, plan, authorization_sha)
                receipt_sha = tranche.digest(receipt)
            calls, input_tokens, output_tokens, latency_ms, cost = db.execute(
                """SELECT COUNT(*), SUM(input_tokens), SUM(output_tokens),
                          SUM(latency_ms), SUM(upper_microcredits)
                   FROM attempts WHERE run_id = ? AND status = 'verified'""",
                (run_id,),
            ).fetchone()
            cells.append(cell | {
                "claimed": requested, "disposition": disposition,
                "scoring_receipt_sha256": receipt_sha,
                "verified_calls": calls, "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "provider_latency_ms_sum": latency_ms, "charge_upper_bound_microcredits": cost,
            })
        attempt_states = dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status"))
        unsettled = [
            {
                "run_id": run_id, "http_status": http_status, "latency_ms": latency,
                "reserved_microcredits": reserve, "response_sha256": response_sha,
            }
            for run_id, http_status, latency, reserve, response_sha in db.execute(
                """SELECT run_id, http_status, latency_ms, reserved_microcredits, response_sha256
                   FROM attempts WHERE status = 'unsettled' ORDER BY id"""
            )
        ]
        accrued, reserved = db.execute(
            """SELECT COALESCE(SUM(upper_microcredits), 0),
                      COALESCE(SUM(CASE WHEN status != 'verified'
                                       THEN reserved_microcredits END), 0)
               FROM attempts"""
        ).fetchone()
    outcomes = Counter(c["disposition"] for c in cells if c["disposition"] is not None)
    accepted = sum(outcomes.values())
    prior = int(Decimal(authorization["prior_exposure_credits"]) * 1_000_000)
    total_upper_bound = prior + accrued + reserved
    if tranche.SUMMARY.is_file():
        summary, summary_sha = tranche.read(tranche.SUMMARY)
        expected = {
            "status": "PASS", "scored": len(cells), "dispositions": dict(outcomes),
            "authorization_sha256": authorization_sha, "dry_plan_sha256": plan_sha,
            "charge_upper_bound_microcredits_including_prior_usage": total_upper_bound,
        }
        if (
            accepted != len(cells) or reserved
            or any(summary.get(k) != v for k, v in expected.items())
        ):
            raise BudgetStop("Terminal summary does not match the 24 revalidated receipts")
        status = "PASS"
    else:
        summary_sha = None
        status = "INCOMPLETE"
        for attempt in unsettled:
            run_id = attempt["run_id"]
            record_path = tranche.RUNS / run_id / "run_record.json"
            if not record_path.is_file():
                continue
            record, record_sha = tranche.read(record_path)
            tranche.RunRecord.model_validate(record)
            if record["run_id"] != run_id or record["resolved"] is not None:
                raise BudgetStop("Unsettled response belongs to a scored or mismatched record")
            attempt["run_record_sha256"] = record_sha
            attempt["trace_status"] = record["status"]
            attempt["infrastructure_reason"] = record["infrastructure_reason"]
        if unsettled and all("trace_status" in attempt for attempt in unsettled):
            status = "HALTED_UNSETTLED"
    return {
        "status": status,
        "planned": len(cells), "claimed": sum(c["claimed"] for c in cells), "accepted": accepted,
        "dispositions": dict(outcomes), "attempt_states": attempt_states,
        "pending": sum(not c["claimed"] for c in cells),
        "claimed_unscored": sum(c["claimed"] for c in cells) - accepted,
        "prior_exposure_credits": authorization["prior_exposure_credits"],
        "verified_charge_upper_bound_microcredits": accrued,
        "unsettled_or_active_reservations_microcredits": reserved,
        "charge_upper_bound_microcredits_including_prior_usage": total_upper_bound,
        "unsettled_attempts": unsettled,
        "authorization_sha256": authorization_sha, "dry_plan_sha256": plan_sha,
        "terminal_summary_sha256": summary_sha, "actual_charges_available": False,
        "cells": cells,
    }


def render_table(report: dict) -> str:
    if report["status"] not in (
        "PASS", "HALTED_UNSETTLED", "PASS_WITH_GOVERNED_EXCLUSION", "HALTED_CONTINUATION",
    ):
        raise BudgetStop("Manuscript accounting requires a terminal tranche disposition")
    indexed = {(c["model_id"], c["agent"], c["condition"]): c for c in report["cells"]}
    models = dict.fromkeys(c["model_id"] for c in report["cells"])
    marks = {"SCORED_RESOLVED": "R", "SCORED_UNRESOLVED": "U"}
    lines = [
        r"\begin{tabular}{@{}llcccr@{}}", r"\toprule",
        r"Model ID & Scaffold & Clean & Retrieval & Ambiguity & Verified calls \\",
        r"\midrule",
    ]
    for model in models:
        for i, (agent, label) in enumerate(AGENTS.items()):
            group = [indexed[model, agent, condition] for condition in CONDITIONS]
            scores = [
                marks.get(c["disposition"], "I" if c["claimed"] else r"\textemdash{}")
                for c in group
            ]
            calls = sum(c["verified_calls"] for c in group)
            model_label = rf"\texttt{{{model}}}" if not i else ""
            columns = [model_label, label, *scores, str(calls)]
            lines.append(" & ".join(columns) + r" \\")
        lines.append(r"\addlinespace[3pt]")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    try:
        report = audit()
        table = render_table(report) if args.table else None
    except BudgetStop as exc:
        raise SystemExit(str(exc)) from None
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if table is not None:
        args.table.write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
