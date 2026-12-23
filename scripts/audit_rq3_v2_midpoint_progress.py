"""Project verified frozen midpoint receipts into a roster census and LaTeX text."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

AUDITS = Path("artifacts/audits")
PRIVATE = Path("artifacts/private/rq3_v2")
ATTEMPTS = PRIVATE / "study_baselines_v1"
QUEUE = PRIVATE / "remaining_midpoints_roster25_36"
FROZEN = Path("artifacts/protocol_amendments/rq3-v2-study-baseline-v1.json")
TERMINAL = AUDITS / "rq3_v2_terminal_roster_accounting.json"
RECONCILED = {
    7: ("rq3_v2_roster07_candidate_code_reconciled.json", "before_sha256"),
    14: ("rq3_v2_roster14_midpoint_collection_reconciled.json", "original_attempt_sha256"),
    16: ("rq3_v2_roster16_midpoint_reconciled.json", "original_attempt_sha256"),
}
PROTECTED = {
    19: ("rq3_v2_roster19_candidate_census_hold.json", "attempt_receipt_sha256"),
    23: ("rq3_v2_roster23_context_limit_hold.json", "attempt_acceptance_sha256"),
    24: ("rq3_v2_roster24_baseline_disposition.json", "attempt_receipt_sha256"),
}
BUDGETS = (0, 512, 1024)
SCORED = "SCORED_FIXED_RETRY_MIDPOINT_PANEL"


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attempt(instance: str) -> Path:
    path = ATTEMPTS / instance
    return Path("\\\\?\\" + str(path.absolute())) if os.name == "nt" else path


def audit() -> dict:
    order = read(FROZEN)["task_order"]
    terminal = read(TERMINAL)
    admitted = {row["roster_position"] for row in terminal["panels"]}
    holds = set(range(1, len(order) + 1)) - admitted
    if holds != {4, 19, 20, 21, 23, 24} or len(order) != 36:
        raise ValueError("The eligible midpoint roster or its frozen holds changed")
    for pos, (name, checksum) in PROTECTED.items():
        original = attempt(order[pos - 1]) / "acceptance.json"
        if (
            read(AUDITS / name)[checksum] != sha(original)
            or read(original)["study_cells"] != 0
            or (original.parent / "offline_grade.json").exists()
        ):
            raise ValueError(f"Position {pos} no longer has its original unscored receipt")

    queue = read(QUEUE / "freeze.json")
    if set(map(int, queue["task_cases"])) != admitted.intersection(range(25, 37)):
        raise ValueError("The remaining midpoint queue differs from the eligible roster")
    terminal_queue = QUEUE / "queue_acceptance.json"
    queue_finished = terminal_queue.is_file()
    if queue_finished and read(terminal_queue)["manifest_sha256"] != sha(QUEUE / "freeze.json"):
        raise ValueError("The terminal queue receipt is bound to a different manifest")
    journal = (QUEUE / "queue.jsonl").read_bytes()
    # Ignore an unfinished last line if the active runner is currently appending it.
    events = [json.loads(line) for line in journal.split(b"\n")[:-1]]
    candidates = [row for row in events if row["phase"] == "panel"]
    keyed = {int(row["case"]): row for row in candidates}
    if len(keyed) != len(candidates) or not keyed.keys() <= admitted:
        raise ValueError("A queue outcome duplicates or falls outside the eligible roster")
    confirmed = {
        pos: row["audit_sha256"]
        for pos, row in keyed.items()
        if row["status"] == "VERIFIED_ACCEPTED"
    }
    held = {pos for pos, row in keyed.items() if row["status"].startswith("HOLD_")}
    if queue_finished:
        final = read(terminal_queue)
        if final["positions"] != candidates or set(keyed) != set(
            map(int, queue["task_cases"])
        ):
            raise ValueError("The terminal queue receipt does not reconcile with its journal")

    panels = []
    for pos in sorted(admitted):
        folder = attempt(order[pos - 1])
        original = folder / "mid_finish/acceptance.json"
        receipt = original
        if pos in RECONCILED:
            name, checksum = RECONCILED[pos]
            receipt = AUDITS / name
            if read(receipt)[checksum] != sha(original):
                raise ValueError(f"Position {pos} reconciliation differs from the original")
        elif pos >= 25:
            if pos not in confirmed:
                continue
            receipt = AUDITS / f"rq3_v2_roster{pos}_midpoint_panel.json"
            evidence = read(receipt)
            result = read(original)
            checkpoint = queue["task_cases"][str(pos)]
            if (
                confirmed[pos] != sha(receipt)
                or evidence["roster_position"] != pos
                or evidence["private_panel_sha256"] != sha(original)
                or evidence["control_sha256"] != sha(folder / "mid_control/acceptance.json")
                or evidence["actions_sha256"] != sha(folder / "mid_actions_acceptance.json")
                or evidence["manifest_sha256"] != sha(folder / "mid_finish_freeze.json")
                or evidence["checkpoint_sha256"] != sha(folder / "half_checkpoint.json")
                or checkpoint["restore_sha256"] != sha(folder / "midpoint_restore_audit.json")
                or [(v["budget_completion_tokens"], v["resolved"]) for v in result["rows"]]
                != [(v["budget_completion_tokens"], v["resolved"]) for v in evidence["rows"]]
            ):
                raise ValueError(f"Position {pos} audit is not bound to its queue and checkpoint")
        data = read(receipt)
        rows = data["rows"]
        if (
            data["status"] != SCORED
            or tuple(row["budget_completion_tokens"] for row in rows) != BUDGETS
            or any(type(row["resolved"]) is not bool for row in rows)
        ):
            raise ValueError(f"Position {pos} does not have three accepted budget arms")
        panels.append(
            {
                "roster_position": pos,
                "receipt_sha256": sha(receipt),
                "resolved_by_budget": {
                    str(row["budget_completion_tokens"]): row["resolved"] for row in rows
                },
            }
        )
    remaining = admitted - {p["roster_position"] for p in panels}
    return {
        "status": "VERIFIED_MIDPOINT_ROSTER_CHECKPOINT",
        "eligible_midpoint_panels": len(admitted),
        "accepted_panels": len(panels),
        "accepted_arms": len(BUDGETS) * len(panels),
        "observed_resolutions_by_budget": {
            str(budget): sum(panel["resolved_by_budget"][str(budget)] for panel in panels)
            for budget in BUDGETS
        },
        "frozen_unscored_baseline_positions": sorted(holds),
        "remaining_eligible_positions": sorted(remaining),
        "held_eligible_positions": sorted(held),
        "pending_eligible_positions": sorted(remaining - held),
        "panels": panels,
        "queue_freeze_sha256": sha(QUEUE / "freeze.json"),
        "terminal_roster_accounting_sha256": sha(TERMINAL),
        "queue_terminal": queue_finished,
    }


def update_results(path: Path, census: dict) -> None:
    accepted = census["accepted_panels"]
    arms = census["accepted_arms"]
    resolved = sum(census["observed_resolutions_by_budget"].values())
    timing = "The extension is ongoing." if not census["queue_terminal"] else (
        "The extension completed its frozen execution queue."
    )
    sentence = (
        f"None of the {arms} accepted midpoint arms resolved its task."
        if resolved == 0
        else f"{resolved} of {arms} accepted midpoint arms resolved their tasks."
    )
    text = path.read_bytes()
    needle = (
        rb"The extension (?:is ongoing|completed its frozen execution queue)\. "
        rb"At the audited checkpoint, 30 of 36 native baselines,\r?\n"
        rb"630 of 756 terminal slots, and (\d+) of 36 midpoint panels were accepted\. "
        rb"(?:None of the \d+ accepted midpoint arms resolved its task\.|"
        rb"\d+ of \d+ accepted midpoint arms resolved their tasks\.)"
    )
    matches = list(re.finditer(needle, text))
    if len(matches) != 1 or int(matches[0].group(1)) > accepted:
        raise ValueError("Expected the existing RQ3 result paragraph without decreasing coverage")
    match = matches[0]
    eol = "\r\n" if b"\r\n" in match.group() else "\n"
    paragraph = (
        f"{timing} At the audited checkpoint, 30 of 36 native baselines,{eol}"
        f"630 of 756 terminal slots, and {accepted} of 36 midpoint panels were accepted. {sentence}"
    )
    path.write_bytes(text[: match.start()] + paragraph.encode() + text[match.end() :])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-audit", action="store_true")
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    census = audit()
    if args.write_audit:
        count = census["accepted_panels"]
        suffix = "_terminal" if census["queue_terminal"] else ""
        name = AUDITS / f"rq3_v2_midpoint_roster_through_{count:02d}_accepted{suffix}.json"
        if name.exists():
            existing = read(name)
            if any(existing.get(key) != value for key, value in census.items() if key in existing):
                raise ValueError("The previously published checkpoint differs")
        else:
            dated = census | {"checked_at_utc": datetime.now(UTC).isoformat()}
            with name.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(dated, stream, indent=2)
                stream.write("\n")
    if args.results:
        update_results(args.results, census)
    print(json.dumps({key: val for key, val in census.items() if key != "panels"}))


if __name__ == "__main__":
    main()
