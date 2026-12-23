"""Finalize Amendment-03 screening without inference or fallback expansion."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AMENDMENT_ID = "swebench-core-v1.5-amendment-03-context-screening"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path("artifacts/protocol_amendments")
    order_path = root / "amendment_03_candidate_order.json"
    authorization_path = root / "amendment_03_human_authorization.json"
    original_path = root / "amendment_03_original_corrected_screen.json"
    order = _load(order_path)
    authorization = _load(authorization_path)
    original = _load(original_path)
    if order["status"] != "FROZEN_BEFORE_SCREENING":
        raise ValueError("Candidate order was not frozen before screening")
    if authorization["status"] != "AUTHORIZED_NARROW_SCOPE":
        raise ValueError("Narrow Amendment-03 authorization missing")
    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for candidate in order["ordered_candidates"]:
        instance_id = candidate["instance_id"]
        stem = instance_id.replace("__", "--")
        candidate_root = root / "candidates/amendment_03" / stem
        screen_path = candidate_root / "corrected_screen.json"
        if not screen_path.is_file():
            attempt = {
                **candidate,
                "condition": "ambiguous_specification",
                "status": "INFEASIBLE",
                "feasible": False,
                "reason": "ambiguity_transformation_unavailable_under_frozen_mechanism",
                "corrected_context_token_estimate": None,
                "frozen_limit": 12000,
                "sha256": None,
            }
        else:
            screen = _load(screen_path)
            row = screen["technical_screen"][0]
            lengths = row["lengths"]
            feasible = bool(row["feasible"])
            attempt = {
                **candidate,
                "condition": "ambiguous_specification",
                "status": "FEASIBLE" if feasible else "INFEASIBLE",
                "feasible": feasible,
                "reason": row["reasons"],
                "corrected_context_token_estimate": lengths[
                    "max_all_selectable_single_file_localization_tokens"
                ],
                "corrected_repair_upper_bound_tokens": lengths[
                    "max_all_selectable_single_file_repair_tokens"
                ],
                "frozen_limit": 12000,
                "worst_case_files": row["worst_case_files"],
                "sha256": _sha256(screen_path),
            }
            if feasible and selected is None:
                selected = attempt
        attempts.append(attempt)
        if selected is not None:
            break
    if selected is not None:
        raise ValueError(
            "A technically feasible candidate needs human solvability review before freeze"
        )
    original_row = original["technical_screen"][0]
    generated = datetime.now(UTC).isoformat()
    output_path = root / f"{AMENDMENT_ID}.json"
    output = {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "parent_protocol": "swebench-core-v1.5-amendment-02",
        "status": "BLOCKED_NO_AUTHORIZED_FEASIBLE_CANDIDATE",
        "frozen": False,
        "generated_at_utc": generated,
        "human_authorization": {
            "path": authorization_path.as_posix(),
            "sha256": _sha256(authorization_path),
        },
        "corrected_rule": original["rule"],
        "regression_reproduction": {
            "source_instance_id": original_row["instance_id"],
            "old_minimum_path_tokens": 4477,
            "observed_runtime_path_tokens": 20665,
            "corrected_conservative_bound_tokens": original_row["lengths"][
                "max_all_selectable_single_file_localization_tokens"
            ],
            "frozen_limit": 12000,
            "correctly_rejected": original_row["feasible"] is False,
            "screen_sha256": _sha256(original_path),
        },
        "candidate_order": {
            "path": order_path.as_posix(),
            "sha256": _sha256(order_path),
            "first_feasible_wins": True,
        },
        "attempts": attempts,
        "selected_replacement": None,
        "inference_performed": False,
        "level_3_or_4_used": False,
        "cross_repository_used": False,
        "blocker": (
            "All nine remaining same-repository, same-split, same-difficulty reserves "
            "are infeasible under the authorized screen or cannot carry the frozen "
            "ambiguity transformation. No authorized replacement exists."
        ),
    }
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    digest = _sha256(output_path)
    output_path.with_suffix(".json.sha256").write_text(
        f"{digest}  {output_path.name}\n", encoding="utf-8"
    )
    report = Path("reports/PROTOCOL_AMENDMENT_03.md")
    table = [
        "| Rank | Candidate | Corrected estimate | Status |",
        "|---:|---|---:|---|",
    ]
    for row in attempts:
        estimate = row["corrected_context_token_estimate"]
        table.append(
            f"| {row['reserve_position']} | `{row['instance_id']}` | "
            f"{estimate if estimate is not None else 'n/a'} | {row['status']} |"
        )
    report.write_text(
        "# Protocol Amendment 03\n\n"
        "Status: **BLOCKED — NOT FROZEN**\n\n"
        "The narrow amendment was human-authorized. The corrected outcome-independent screen "
        "reproduces and rejects the original 4,477-versus-20,665-token miss. Candidate order "
        "was frozen before screening. No model inference, outcome inspection, cap change, "
        "truncation, or fallback expansion occurred.\n\n"
        + "\n".join(table)
        + "\n\nAll authorized candidates are infeasible or cannot preserve the frozen ambiguity "
        "transformation. No replacement is selected, so Tranche 05 remains failed and wider "
        "scale-up remains stopped.\n\n"
        f"Machine artifact SHA-256: `{digest}`.\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": output["status"], "sha256": digest}))


if __name__ == "__main__":
    main()
