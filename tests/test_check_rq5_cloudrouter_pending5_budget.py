import json
import shutil
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest

from scripts import check_rq5_cloudrouter_pending5_budget as pending5
from scripts.check_rq5_cloudrouter_pending5_budget import (
    GATE,
    PENDING9_LEDGER,
    RATE_FREEZE,
    TERMINAL,
    TOKEN_SENSITIVITY,
    calculate,
    check_frozen_scope,
    check_token_records,
    sha256,
)


@pytest.fixture()
def gate():
    return json.loads((Path(__file__).resolve().parents[1] / GATE).read_bytes())


def test_missing_charge_keeps_full_reserve(gate):
    report = calculate(gate)
    assert report["status"] == "WAITING_FOR_SETTLED_CHARGE"
    assert report["exposure_before_next_reservation_cny"] == "406.281292"
    assert report["headroom_after_next_reservation_cny"] == "-149.616204"
    assert len(report["frozen_candidate_run_ids"]) == 5
    assert report["live_execution_authorized"] is False


@pytest.mark.parametrize(
    ("charge", "status", "headroom"),
    [
        ("18.678707", "WITHIN_CAP_FOR_NEXT_RESERVATION", "0.000001"),
        ("18.678708", "WITHIN_CAP_FOR_NEXT_RESERVATION", "0.000000"),
        ("18.6787081", "OVER_CAP", "-0.000001"),
    ],
)
def test_cap_at_frozen_boundary(gate, charge, status, headroom):
    report = calculate(gate, Decimal(charge))
    assert report["status"] == status
    assert report["headroom_after_next_reservation_cny"] == headroom
    assert report["live_execution_authorized"] is False


def test_changed_historical_exposure_fails_closed(gate):
    gate["budget"]["exposure_besides_gpt_attempt_microcredits"] -= 1
    with pytest.raises(ValueError, match="do not reconcile"):
        calculate(gate, Decimal("0"))


def test_pending_scope_rejects_a_new_claim_before_a_billed_attempt(tmp_path, gate, monkeypatch):
    terminal = tmp_path / TERMINAL
    terminal.parent.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[1]
    audit = json.loads((repo / TERMINAL).read_bytes())
    monkeypatch.setattr(pending5, "STATE", Path("state"))
    state = tmp_path / pending5.STATE / "fixture"
    state.mkdir(parents=True)
    for cell in audit["cells"]:
        if cell["disposition"] is None:
            continue
        run_id = cell["run_id"]
        receipt = state / "runs" / run_id / "offline_evaluation" / "receipt.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps({"fixture_run_id": run_id}), encoding="utf-8")
        cell["scoring_receipt_sha256"] = gate["scored_receipt_sha256"][run_id] = sha256(receipt)
    terminal.write_text(json.dumps(audit), encoding="utf-8")
    gate["terminal_audit_sha256"] = sha256(terminal)
    ledger = state / "cost_guard.sqlite"
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("""CREATE TABLE attempts (run_id, model, status,
                       reserved_microcredits, upper_microcredits)""")
        db.executemany(
            "INSERT INTO attempts VALUES (?, 'gemini-3.8-flash', 'unsettled', ?, NULL)",
            [(row["run_id"], row["reserved_microcredits"])
             for row in gate["historical_gemini_reservations"]],
        )
    gate["ledgers_sha256"] = {"fixture": sha256(ledger)}
    check_frozen_scope(tmp_path, gate)
    claim = state / "claims" / (gate["untouched_cells"][0]["run_id"] + ".json")
    claim.parent.mkdir()
    claim.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="historical claim"):
        check_frozen_scope(tmp_path, gate)


def test_identical_request_tokens_are_only_a_reference(tmp_path, gate):
    repo = Path(__file__).resolve().parents[1]
    for relative in (GATE, RATE_FREEZE, TOKEN_SENSITIVITY):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / relative, tmp_path / relative)
    evidence = json.loads((tmp_path / TOKEN_SENSITIVITY).read_bytes())
    matched, stopped = evidence["identical_verified_request"], gate["unsettled_attempt"]
    ledger = tmp_path / PENDING9_LEDGER
    ledger.parent.mkdir(parents=True)
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("""CREATE TABLE attempts (id, model, status, request_sha256, response_sha256,
                      http_status, input_tokens, output_tokens, upper_microcredits)""")
        db.executemany("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            (matched["attempt_id"], stopped["model"], "verified", evidence["request_sha256"],
             "other-response", 200, matched["input_tokens"], matched["output_tokens"],
             matched["estimated_charge_microcny"]),
            (stopped["id"], stopped["model"], "unsettled", evidence["request_sha256"],
             stopped["response_sha256"], 200, None, None, None),
        ])
    diagnostic = check_token_records(tmp_path, gate)
    assert diagnostic["reference_estimated_charge_cny"] == "0.553408"
    assert diagnostic["unsettled_attempt_has_valid_token_counts"] is False
    assert diagnostic["stress_exposure_with_next_reserve_cny"] == "443.692652"
    assert diagnostic["stress_within_cap"] is False
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE attempts SET request_sha256 = 'mismatch' WHERE id = ?", (stopped["id"],))
    with pytest.raises(ValueError, match="no longer match"):
        check_token_records(tmp_path, gate)
