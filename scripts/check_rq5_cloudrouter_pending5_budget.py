"""Recheck the frozen five-cell CloudRouter budget without making provider requests."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from scripts.audit_cpu_human_gates import sha256
from scripts.rq5_cloudrouter_budget import RateCeiling, _microcredits

ANALYSIS = Path("artifacts/analysis/rq5_api")
STATE = Path("artifacts/private/rq5_cloudrouter_tranche01")
GATE = ANALYSIS / "cloudrouter_pending5_reconciliation_gate.20261215.json"
TERMINAL = ANALYSIS / "cloudrouter_pending9_terminal.20261215.json"
TOKEN_SENSITIVITY = ANALYSIS / "cloudrouter_pending5_token_sensitivity.20261215.json"
RATE_FREEZE = Path("artifacts/frozen/rq5_cloudrouter_windows_transport_recovery.v1.json")
PENDING9_LEDGER = STATE / "windows_pending9_recovery_v1" / "cost_guard.sqlite"


def check_frozen_scope(repo: Path, gate: dict) -> None:
    """Keep the five eligible IDs separate from all historical attempts and scores."""
    terminal = repo / TERMINAL
    if sha256(terminal) != gate["terminal_audit_sha256"]:
        raise ValueError("Historical CloudRouter terminal audit changed")
    prior = json.loads(terminal.read_bytes())["cells"]
    eligible = {cell["run_id"]: cell for cell in gate["untouched_cells"]}
    unclaimed = {cell["run_id"]: cell for cell in prior if not cell["claimed"]}
    if (len(eligible) != 5 or len(gate["untouched_cells"]) != 5
            or eligible.keys() != unclaimed.keys()
            or any(cell["model_id"] != "gpt-5.6-terra" or any(
                unclaimed[run_id][field] != value for field, value in cell.items()
            ) for run_id, cell in eligible.items())):
        raise ValueError("The proposed cells differ from the five untouched frozen cells")
    scored = {cell["run_id"]: cell["scoring_receipt_sha256"]
              for cell in prior if cell["disposition"] is not None}
    reserves = {cell["run_id"]: cell["reserved_microcredits"]
                for cell in gate["historical_gemini_reservations"]}
    if (len(scored) != 16 or scored != gate["scored_receipt_sha256"]
            or set(eligible) & (scored.keys() | reserves.keys()) or len(reserves) != 2):
        raise ValueError("The frozen score census or Gemini reserves changed")
    receipts = {run_id: [] for run_id in scored}
    unsettled = {run_id: [] for run_id in reserves}
    for name, expected_hash in gate["ledgers_sha256"].items():
        state = repo / STATE / name
        ledger = state / "cost_guard.sqlite"
        if sha256(ledger) != expected_hash:
            raise ValueError(f"Frozen ledger changed: {name}")
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            attempted = {row[0] for row in db.execute("SELECT DISTINCT run_id FROM attempts")}
            for run_id in reserves:
                unsettled[run_id].extend(db.execute(
                    """SELECT model, status, reserved_microcredits, upper_microcredits
                       FROM attempts WHERE run_id = ? AND status != 'verified'""", (run_id,),
                ))
        if eligible.keys() & attempted or any(
            (state / "claims" / f"{run_id}.json").exists() or (state / "runs" / run_id).exists()
            for run_id in eligible
        ):
            raise ValueError("A proposed cell already has a historical claim or attempt")
        for run_id, digests in receipts.items():
            receipt = state / "runs" / run_id / "offline_evaluation" / "receipt.json"
            if receipt.is_file():
                digests.append(sha256(receipt))
    if any(receipts[run_id] != [digest] for run_id, digest in scored.items()):
        raise ValueError("A historical scoring receipt changed or was duplicated")
    if any(unsettled[run_id] != [("gemini-3.8-flash", "unsettled", reserve, None)]
           for run_id, reserve in reserves.items()):
        raise ValueError("The historical Gemini reservations no longer match their ledgers")


def calculate(gate: dict, charge: Decimal | None = None) -> dict:
    budget = gate["budget"]
    cap = budget["cap_microcredits"]
    prior = budget["exposure_besides_gpt_attempt_microcredits"]
    reserve = gate["unsettled_attempt"]["reserved_microcredits"]
    next_reserve = budget["next_gpt_reservation_microcredits"]
    maximum = cap - prior - next_reserve
    if (
        cap != 424_960_000
        or prior + reserve != budget["current_estimated_exposure_microcredits"]
        or maximum != budget["maximum_verified_gpt_charge_to_admit_next_request_microcredits"]
    ):
        raise ValueError("Frozen cap and historical reserves do not reconcile")
    exposure = prior + (reserve if charge is None else _microcredits(charge))
    headroom = cap - exposure - next_reserve
    if charge is None:
        status = "WAITING_FOR_SETTLED_CHARGE"
    else:
        status = "WITHIN_CAP_FOR_NEXT_RESERVATION" if headroom >= 0 else "OVER_CAP"
    return {
        "status": status,
        "cap_cny": format(Decimal(cap).scaleb(-6), ".6f"),
        "maximum_settled_charge_cny": format(Decimal(maximum).scaleb(-6), ".6f"),
        "exposure_before_next_reservation_cny": format(Decimal(exposure).scaleb(-6), ".6f"),
        "next_request_reservation_cny": format(Decimal(next_reserve).scaleb(-6), ".6f"),
        "headroom_after_next_reservation_cny": format(Decimal(headroom).scaleb(-6), ".6f"),
        "frozen_candidate_run_ids": [cell["run_id"] for cell in gate["untouched_cells"]],
        "live_execution_authorized": False,
    }


def check_token_records(repo: Path, gate: dict) -> dict:
    """Replay the adjacent-request estimate without reducing the unresolved reserve."""
    sensitivity = json.loads((repo / TOKEN_SENSITIVITY).read_bytes())
    if (sha256(repo / GATE) != sensitivity["original_reconciliation_gate_sha256"]
            or sha256(repo / RATE_FREEZE) != sensitivity["rate_freeze_sha256"]):
        raise ValueError("Token-price sensitivity inputs changed")
    stopped = gate["unsettled_attempt"]
    reference = sensitivity["identical_verified_request"]
    ledger = (repo / PENDING9_LEDGER).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(ledger, uri=True)) as db:
        db.row_factory = sqlite3.Row
        attempts = {row["id"]: row for row in db.execute(
            """SELECT id, model, status, request_sha256, response_sha256, http_status,
                      input_tokens, output_tokens, upper_microcredits
               FROM attempts WHERE id IN (?, ?)""",
            (reference["attempt_id"], stopped["id"]),
        )}
    matched = attempts.get(reference["attempt_id"])
    unresolved = attempts.get(stopped["id"])
    if (matched is None or unresolved is None or matched["status"] != "verified"
            or unresolved["status"] != "unsettled"
            or matched["model"] != unresolved["model"] or unresolved["model"] != stopped["model"]
            or matched["request_sha256"] != sensitivity["request_sha256"]
            or unresolved["request_sha256"] != sensitivity["request_sha256"]
            or unresolved["http_status"] != stopped["http_status"]
            or unresolved["response_sha256"] != stopped["response_sha256"]
            or any(unresolved[field] is not None for field in (
                "input_tokens", "output_tokens", "upper_microcredits"
            ))):
        raise ValueError("The token records no longer match the frozen unresolved response")
    inputs, outputs = matched["input_tokens"], matched["output_tokens"]
    rate = json.loads((repo / RATE_FREEZE).read_bytes())["public_rate_ceilings"][stopped["model"]]
    ceiling = RateCeiling(rate["prompt_token_limit"], Decimal(rate["input_per_million"]),
                          Decimal(rate["output_per_million"]), Decimal(rate["per_request"]))
    reference_cost = ceiling.upper_charge(inputs, outputs)
    model_output_limit = sensitivity["provider_model_limit"]["output_tokens"]
    stress_cost = ceiling.upper_charge(inputs, model_output_limit)
    stress = sensitivity["gate_sensitivity"]
    recorded_stress_cost = stress["same_input_as_verified_request_plus_model_max_output_microcny"]
    budget = gate["budget"]
    exposure = (budget["exposure_besides_gpt_attempt_microcredits"] + stress_cost
                + budget["next_gpt_reservation_microcredits"])
    if (inputs != reference["input_tokens"] or outputs != reference["output_tokens"]
            or reference_cost != matched["upper_microcredits"]
            or reference_cost != reference["estimated_charge_microcny"]
            or stress_cost != recorded_stress_cost
            or exposure != stress["combined_exposure_and_next_reserve_at_stress_microcny"]):
        raise ValueError("Token-price sensitivity did not reproduce")
    return {
        "reference_attempt_id": matched["id"],
        "reference_input_tokens": inputs,
        "reference_output_tokens": outputs,
        "reference_estimated_charge_cny": format(Decimal(reference_cost).scaleb(-6), ".6f"),
        "unsettled_attempt_id": unresolved["id"],
        "unsettled_attempt_has_valid_token_counts": False,
        "stress_output_tokens": model_output_limit,
        "stress_exposure_with_next_reserve_cny": format(Decimal(exposure).scaleb(-6), ".6f"),
        "stress_within_cap": exposure <= budget["cap_microcredits"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--receipt", type=Path, help="Original redacted provider record")
    parser.add_argument(
        "--settled-charge-cny",
        type=Decimal,
        help="CNY amount after matching the provider record to the unsettled request",
    )
    args = parser.parse_args()
    if (args.receipt is None) != (args.settled_charge_cny is None):
        parser.error("Supply both the matched receipt and its settled CNY charge, or neither")
    gate = json.loads((args.repo / GATE).read_bytes())
    check_frozen_scope(args.repo, gate)
    result = calculate(gate, args.settled_charge_cny)
    result["token_price_check"] = check_token_records(args.repo, gate)
    if args.receipt is not None:
        result["receipt_sha256"] = sha256(args.receipt)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
