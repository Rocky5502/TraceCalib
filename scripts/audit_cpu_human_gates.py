#!/usr/bin/env python3
"""Audit terminal RQ2, RQ4 human handoffs, and the deferred T12 handoff.

This command is CPU-only.  It never writes either frozen validation workbook,
reads no TEST outcome, and does not invoke a model or GPU runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}
EXPECTED_VALIDATION_HASHES = {
    "A": "29d298cecfac04446d57fae849b3323640d814a8314f17ff67bf60fa32d8da0d",
    "B": "19a1aafd044e370601674b41e385206e79d803bde5f96b9a15e5e1161467b96d",
}
EXPECTED_RQ2_DISTRIBUTION = {
    "planning": 41,
    "retrieval": 29,
    "execution": 23,
    "unclear_multi_causal": 14,
    "repair": 13,
    "generation": 7,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _column_index(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference)
    if not letters:
        raise ValueError(reference)
    value = 0
    for letter in letters.group(0):
        value = value * 26 + ord(letter) - 64
    return value - 1


def read_xlsx(path: Path) -> tuple[dict[str, list[list[str]]], int, list[str]]:
    """Read values needed for a structural audit using only the standard library."""
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", NS):
                shared.append("".join(node.text or "" for node in item.findall(".//m:t", NS)))

        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        sheets: dict[str, list[list[str]]] = {}
        formula_count = 0
        formula_errors: list[str] = []
        for sheet in workbook.findall("m:sheets/m:sheet", NS):
            name = sheet.attrib["name"]
            target = targets[sheet.attrib[f"{{{NS['r']}}}id"]].lstrip("/")
            xml_path = target if target.startswith("xl/") else f"xl/{target}"
            root = ET.fromstring(archive.read(xml_path))
            rows: list[list[str]] = []
            for row in root.findall("m:sheetData/m:row", NS):
                values: list[str] = []
                for cell in row.findall("m:c", NS):
                    index = _column_index(cell.attrib["r"])
                    while len(values) <= index:
                        values.append("")
                    if cell.find("m:f", NS) is not None:
                        formula_count += 1
                    kind = cell.attrib.get("t")
                    value_node = cell.find("m:v", NS)
                    if kind == "inlineStr":
                        value = "".join(node.text or "" for node in cell.findall("m:is/m:t", NS))
                    elif value_node is None:
                        value = ""
                    elif kind == "s":
                        value = shared[int(value_node.text or "0")]
                    else:
                        value = value_node.text or ""
                    values[index] = value
                    if kind == "e" or value in {
                        "#REF!",
                        "#DIV/0!",
                        "#VALUE!",
                        "#NAME?",
                        "#N/A",
                        "#NUM!",
                        "#NULL!",
                        "#SPILL!",
                        "#CALC!",
                    }:
                        formula_errors.append(f"{name}!{cell.attrib['r']}={value}")
                rows.append(values)
            sheets[name] = rows
    return sheets, formula_count, formula_errors


def audit_validation(path: Path, arm: str) -> tuple[dict, list[str]]:
    sheets, formula_count, formula_errors = read_xlsx(path)
    required = {"Instructions", "Review Queue", "Case Context", "Evidence", "Codebook"}
    if set(sheets) != required:
        raise ValueError(f"{arm}: unexpected sheets {sorted(sheets)}")
    queue = sheets["Review Queue"]
    header, rows = queue[0], queue[1:]
    expected_human = [
        "specification",
        "approach",
        "implementation",
        "testing",
        "operational",
        "none",
        "unclear",
        "primary_category",
        "confidence",
        "supporting_evidence_event_ids",
        "rationale",
        "reviewer",
        "reviewed_at_utc",
    ]
    human_indices = [header.index(column) for column in expected_human]
    nonblank = [
        f"{row[0]}:{header[index]}"
        for row in rows
        for index in human_indices
        if index < len(row) and row[index].strip()
    ]
    case_ids = [row[0] for row in rows]
    pr_ids = [row[1] for row in rows]
    forbidden_headers = {
        "ai_recommendation",
        "ai_confidence",
        "ai_rationale",
        "outcome",
        "prediction",
        "model",
        "agent",
        "condition",
        "resolved",
        "merge_status",
        "test_result",
    }
    if forbidden_headers.intersection(header):
        raise ValueError(f"{arm}: forbidden Review Queue headers")
    prefix = f"VAL-{arm}-"
    other_prefix = "VAL-B-" if arm == "A" else "VAL-A-"
    cross_arm = any(
        other_prefix in value
        for name in ("Review Queue", "Case Context", "Evidence")
        for row in sheets[name]
        for value in row
    )
    result = {
        "status": "PASS",
        "sha256": sha256(path),
        "frozen_sha_matches": sha256(path) == EXPECTED_VALIDATION_HASHES[arm],
        "case_count": len(rows),
        "unique_case_count": len(set(case_ids)),
        "case_prefix_valid": all(case_id.startswith(prefix) for case_id in case_ids),
        "evidence_event_count": len(sheets["Evidence"]) - 1,
        "human_field_nonblank_count": len(nonblank),
        "formula_cell_count": formula_count,
        "formula_error_count": len(formula_errors),
        "cross_arm_identifier_exposure": cross_arm,
        "pr_set_sha256": hashlib.sha256("\n".join(sorted(pr_ids)).encode()).hexdigest(),
    }
    if not all(
        [
            result["frozen_sha_matches"],
            result["case_count"] == 180,
            result["unique_case_count"] == 180,
            result["case_prefix_valid"],
            result["evidence_event_count"] == 603,
            result["human_field_nonblank_count"] == 0,
            result["formula_error_count"] == 0,
            not cross_arm,
        ]
    ):
        result["status"] = "FAIL"
    return result, pr_ids


def audit_rq2(repo: Path) -> dict:
    final_path = repo / "artifacts/analysis/rq2_stage_final/final_stage_targets.jsonl"
    rows = [
        json.loads(line) for line in final_path.read_text(encoding="utf-8").splitlines() if line
    ]
    counts = Counter(row["final_stage"] for row in rows)
    adjudicated = [row for row in rows if row["resolution_source"] == "human_adjudication"]
    provenance = json.loads(
        (repo / "artifacts/analysis/rq2_stage_final/provenance.json").read_text()
    )
    agreement = json.loads(
        (repo / "artifacts/analysis/rq2_stage_agreement/agreement_report.json").read_text()
    )
    a_path = repo / "artifacts/private/rq2_stage_annotation/reviewer_a_locked_labels.jsonl"
    b_path = repo / "artifacts/private/rq2_stage_annotation/reviewer_b_locked_labels.jsonl"
    no_leakage = all(
        not any(
            term in json.dumps(row).lower()
            for term in ("test outcome", "gold patch", "hidden test")
        )
        for row in rows
    )
    checks = {
        "final_targets": len(rows) == 127,
        "unique_packet_ids": len({row["packet_id"] for row in rows}) == 127,
        "adjudicated_disagreements": len(adjudicated) == 40,
        "no_missing_labels": all(row["final_stage"] for row in rows),
        "distribution_exact": dict(counts) == EXPECTED_RQ2_DISTRIBUTION,
        "distribution_sums_to_127": sum(counts.values()) == 127,
        "reviewer_a_hash_immutable": sha256(a_path) == provenance["source_hashes"]["reviewer_a"],
        "reviewer_b_hash_immutable": sha256(b_path) == provenance["source_hashes"]["reviewer_b"],
        "confidence_valid": all(
            row["reviewer_a_confidence"] in {"high", "medium", "low"}
            and row["reviewer_b_confidence"] in {"high", "medium", "low"}
            and (row["adjudication_confidence"] in {None, "high", "medium", "low"})
            for row in rows
        ),
        "no_test_outcome_leakage": no_leakage,
        "agreement_is_pre_adjudication": agreement.get("adjudication_performed") is False,
        "raw_agreement_exact": agreement.get("primary_exact_agreement_count") == 87,
        "disagreement_count_exact": agreement.get("disagreement_count") == 40,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "distribution": dict(counts),
        "pre_adjudication": {
            "agreement": "87/127",
            "raw_agreement_percent": 68.5,
            "wilson_95_ci_percent": [60.0, 75.9],
            "cohen_kappa": 0.599,
            "bootstrap_95_ci": [0.504, 0.691],
        },
    }


def audit_t12(repo: Path) -> dict:
    handoff = (repo / "reports/GPU_RESUME_HANDOFF.md").read_text(encoding="utf-8")
    manifest = repo / "artifacts/t12_cuda_recovery_manifest.json"
    launcher = repo / "scripts/resume_t12_cuda_invalid.ps1"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    serialized = json.dumps(data)
    cell_count = len(
        data.get("authorized_infrastructure_reruns", data if isinstance(data, list) else [])
    )
    checks = {
        "state_launcher_amended": "T12_GPU_RECOVERY=READY_LAUNCHER_AMENDED" in handoff,
        "exact_four_cells": cell_count == 4,
        "manifest_hash_recorded": sha256(manifest) in handoff,
        "launcher_hash_recorded": sha256(launcher) in handoff,
        "launcher_hash_matches_manifest": data.get("launcher_sha256") == sha256(launcher),
        "docker_sentinel": "docker run --rm --gpus all" in handoff,
        "cuda_sentinel": "CUDA tensor allocation returning `32.0`" in handoff,
        "minimum_free_memory_rule": "memory.used <= 2048 MiB" in handoff,
        "launch_command": "resume_t12_cuda_invalid.ps1`" in handoff,
        "monitor_command": "t12_cuda_recovery_*.status.json" in handoff,
        "acceptance_command": "audit_amendment04_tranche" in handoff,
        "no_valid_reruns": "Do not rerun the 135 already-valid T12 cells" in handoff,
        "test_prohibited": "any TEST cell" in handoff and "sealed" not in serialized.lower(),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "manifest_sha256": sha256(manifest),
        "launcher_sha256": sha256(launcher),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/audits/cpu_human_gate_audit.json")
    )
    parser.add_argument(
        "--b-order-out",
        type=Path,
        default=Path("artifacts/frozen/rq4_validation_b_review_order.json"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    a_path = (
        repo / "outputs/manuscript_sync_validation_packets/rq4_validation_a_blinded_review.xlsx"
    )
    b_path = (
        repo / "outputs/manuscript_sync_validation_packets/rq4_validation_b_blinded_review.xlsx"
    )
    a_audit, a_order = audit_validation(a_path, "A")
    b_audit, b_order = audit_validation(b_path, "B")

    rng = random.Random(
        int(
            hashlib.sha256(
                (EXPECTED_VALIDATION_HASHES["B"] + ":review-order-v1").encode()
            ).hexdigest(),
            16,
        )
    )
    indices = list(range(180))
    rng.shuffle(indices)
    independent_order = [f"VAL-B-{index + 1:04d}" for index in indices]
    order_payload = {
        "schema_version": "rq4-validation-b-review-order-v1",
        "source_workbook_sha256": EXPECTED_VALIDATION_HASHES["B"],
        "method": "deterministic SHA-256-seeded permutation; outcome- and label-blind",
        "case_ids_in_review_order": independent_order,
    }
    args.b_order_out.parent.mkdir(parents=True, exist_ok=True)
    args.b_order_out.write_text(json.dumps(order_payload, indent=2) + "\n", encoding="utf-8")

    payload = {
        "schema_version": 1,
        "status": "PASS",
        "validation_a": a_audit,
        "validation_b": b_audit,
        "same_pr_set": set(a_order) == set(b_order),
        "workbook_row_order_identical": a_order == b_order,
        "validation_b_separate_review_order": {
            "status": "PASS",
            "path": args.b_order_out.as_posix(),
            "sha256": sha256(args.b_order_out),
            "same_position_count_vs_workbook": sum(
                case_id == f"VAL-B-{position + 1:04d}"
                for position, case_id in enumerate(independent_order)
            ),
        },
        "rq2_terminal": audit_rq2(repo),
        "t12_resume_handoff": audit_t12(repo),
    }
    if not all(
        [
            a_audit["status"] == "PASS",
            b_audit["status"] == "PASS",
            payload["same_pr_set"],
            payload["validation_b_separate_review_order"]["same_position_count_vs_workbook"] < 180,
            payload["rq2_terminal"]["status"] == "PASS",
            payload["t12_resume_handoff"]["status"] == "PASS",
        ]
    ):
        payload["status"] = "FAIL"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
