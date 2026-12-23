"""Validate which authorized review package a human returned."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from scripts.audit_cpu_human_gates import read_xlsx, sha256

HUMAN_PROVENANCE = {"ai_assisted_human_reviewed", "independent_human_reviewed"}


def provenance_summary(values: Iterable[str]) -> dict:
    counts = dict(Counter(values))
    if not counts or set(counts) - HUMAN_PROVENANCE:
        raise ValueError("Invalid human annotation provenance")
    return {
        "annotation_provenance": next(iter(counts)) if len(counts) == 1 else "mixed_human_reviewed",
        "annotation_provenance_counts": counts,
    }


def verify_provenance_summary(values: Iterable[str], receipt: dict) -> None:
    summary = provenance_summary(values)
    if summary["annotation_provenance"] != receipt["annotation_provenance"]:
        raise ValueError("Reviewer provenance disagrees with the lock receipt")
    if (
        "annotation_provenance_counts" in receipt
        or summary["annotation_provenance"] == "mixed_human_reviewed"
    ):
        if summary["annotation_provenance_counts"] != receipt.get("annotation_provenance_counts"):
            raise ValueError("Reviewer provenance counts disagree with the lock receipt")


def approved_aid_path(repo: Path, workbook_stem: str) -> Path:
    return (
        repo / "outputs/tracecalib-review-aid-import" / f"{workbook_stem}_Human_Confirmation.xlsx"
    )


def _without_blank_tail(values: list) -> list:
    end = len(values)
    while end and not values[end - 1]:
        end -= 1
    return values[:end]


def _sheet_values(rows: list[list[str]]) -> list[list[str]]:
    return _without_blank_tail([_without_blank_tail(row) for row in rows])


def review_provenance(
    frozen: dict[str, list[list[str]]],
    returned: dict[str, list[list[str]]],
    aid_path: Path | None,
) -> str:
    if not frozen.keys() <= returned.keys():
        raise ValueError("returned workbook sheet names differ from the frozen workbook")
    if any(
        _sheet_values(returned[name]) != _sheet_values(frozen[name])
        for name in frozen
        if name != "Review Queue"
    ):
        raise ValueError("frozen review instructions, evidence, or codebook changed")

    base_header = frozen["Review Queue"][0]
    header, *rows = returned["Review Queue"]
    if any(len(row) > len(header) and any(row[len(header) :]) for row in rows):
        raise ValueError("review queue contains values outside its declared schema")
    if header == base_header:
        if returned.keys() != frozen.keys():
            raise ValueError("unapproved sheets in the returned workbook")
        return "independent_human_reviewed"

    if aid_path is None or not aid_path.is_file():
        raise ValueError("review queue differs from the frozen schema without an approved aid")
    manifest_path = aid_path.parent / "AI_ASSISTED_REVIEW_IMPORT_AUDIT.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [
        entry["output_sha256"]
        for entry in manifest["workbooks"]
        if Path(entry["output"]).name == aid_path.name
    ]
    if matches != [sha256(aid_path)]:
        raise ValueError("assigned AI-aid workbook digest does not match its intake audit")
    approved, formulas, errors = read_xlsx(aid_path)
    if returned.keys() != approved.keys() or any(
        _sheet_values(returned[name]) != _sheet_values(approved[name])
        for name in returned.keys() - frozen.keys()
    ):
        raise ValueError("approved AI-aid instructions changed")
    approved_header, *approved_rows = approved["Review Queue"]
    width = len(base_header)
    if (
        formulas
        or errors
        or header != approved_header
        or header[:width] != base_header
        or not all(name.startswith("ai_draft_") for name in header[width:])
    ):
        raise ValueError("review queue differs from the approved AI-aid schema")
    approved_by_id = {row[0]: row[width:] for row in approved_rows}
    if any(
        not row
        or row[0] not in approved_by_id
        or _without_blank_tail(row[width:]) != _without_blank_tail(approved_by_id[row[0]])
        for row in rows
    ):
        raise ValueError("assigned AI-aid fields changed")
    return "ai_assisted_human_reviewed"
