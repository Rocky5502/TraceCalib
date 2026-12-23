"""Finalize the authorized Amendment-03 Level-2 screen without inference."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite final artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    amendment_root = ROOT / "artifacts/protocol_amendments"
    order_path = amendment_root / "amendment_03_level2_candidate_order.json"
    order = _load(order_path)
    if order.get("status") != "FROZEN_BEFORE_SCREENING":
        raise ValueError("Level-2 candidate order was not frozen before screening")
    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for candidate in order["eligible_candidates"]:
        instance_id = str(candidate["instance_id"])
        stem = instance_id.replace("__", "--")
        screen_path = (
            amendment_root
            / "candidates/amendment_03_level2"
            / stem
            / "corrected_screen.json"
        )
        screen = _load(screen_path)
        if screen.get("inference_performed") is True:
            raise ValueError(f"Screen unexpectedly performed inference: {instance_id}")
        if screen.get("outcome_independent") is not True or "model_output" not in screen.get(
            "forbidden_inputs", []
        ):
            raise ValueError(f"Screen is not outcome-independent: {instance_id}")
        if len(screen.get("technical_screen") or []) != 1:
            raise ValueError(f"Expected one technical screen row: {instance_id}")
        row = screen["technical_screen"][0]
        if str(row["instance_id"]) != instance_id:
            raise ValueError(f"Screen order mismatch: {instance_id}")
        lengths = row["lengths"]
        attempt = {
            "screen_order": candidate["screen_order"],
            "instance_id": instance_id,
            "repository": candidate["repository"],
            "candidate_difficulty_band": candidate["candidate_difficulty_band"],
            "ambiguity_transform_method": candidate["ambiguity_transform"]["method"],
            "feasible": bool(row["feasible"]),
            "reason_classes": list(row["reasons"]),
            "localization_upper_bound_tokens": lengths[
                "max_all_selectable_single_file_localization_tokens"
            ],
            "repair_upper_bound_tokens": lengths[
                "max_all_selectable_single_file_repair_tokens"
            ],
            "worst_case_files": row["worst_case_files"],
            "screen_path": screen_path.relative_to(ROOT).as_posix(),
            "screen_sha256": _sha256(screen_path),
        }
        attempts.append(attempt)
        if attempt["feasible"]:
            selected = attempt
            break
    if len(attempts) != len(order["eligible_candidates"]) and selected is None:
        raise ValueError("Frozen Level-2 order was not completely screened")

    generated_at = datetime.now(UTC).isoformat()
    localization = [row["localization_upper_bound_tokens"] for row in attempts]
    repair = [row["repair_upper_bound_tokens"] for row in attempts]
    status = (
        "TECHNICALLY_FEASIBLE_PENDING_HUMAN_SOLVABILITY"
        if selected is not None
        else "NO_LEVEL_2_CANDIDATE"
    )
    payload = {
        "schema_version": 1,
        "amendment_id": order["amendment_id"],
        "status": status,
        "generated_at_utc": generated_at,
        "outcome_independent": True,
        "inference_performed": False,
        "candidate_order": {
            "path": order_path.relative_to(ROOT).as_posix(),
            "sha256": _sha256(order_path),
            "candidate_universe_count": (
                order["eligible_candidate_count"] + order["excluded_candidate_count"]
            ),
            "eligible_count": order["eligible_candidate_count"],
            "first_feasible_wins": True,
        },
        "screened_count": len(attempts),
        "attempts": attempts,
        "token_ranges": {
            "localization_upper_bound_min": min(localization),
            "localization_upper_bound_max": max(localization),
            "repair_upper_bound_min": min(repair),
            "repair_upper_bound_max": max(repair),
            "frozen_primary_limit": 12000,
        },
        "failure_reason_class_counts": {
            reason: sum(reason in row["reason_classes"] for row in attempts)
            for reason in sorted({reason for row in attempts for reason in row["reason_classes"]})
        },
        "selected_replacement": selected,
        "human_solvability_review_required": selected is not None,
        "t05_gate": "FAIL" if selected is None else "PENDING_HUMAN_SOLVABILITY",
        "recommendation_not_executed": (
            "Prefer a governed technical exclusion with transparent missingness and a "
            "prespecified exclusion sensitivity over cross-repository substitution. This "
            "preserves repository balance and avoids introducing a scientifically different "
            "task; cross-repository fallback remains unauthorized."
            if selected is None
            else None
        ),
    }
    output = amendment_root / "amendment_03_level2_screening_result.json"
    _write_once(output, payload)
    _write_once(
        output.with_suffix(output.suffix + ".sha256"),
        {
            "algorithm": "sha256",
            "path": output.relative_to(ROOT).as_posix(),
            "sha256": _sha256(output),
        },
    )
    print(
        json.dumps(
            {
                "status": status,
                "screened": len(attempts),
                "selected": selected["instance_id"] if selected else None,
                "sha256": _sha256(output),
            }
        )
    )


if __name__ == "__main__":
    main()
