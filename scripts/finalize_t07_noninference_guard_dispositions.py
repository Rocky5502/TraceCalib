"""Finalize T07 guards that have no exact frozen screen under a no-inference rule."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slug(value: str) -> str:
    return value.replace("__", "--")


def build(candidate_path: Path) -> dict[str, Any]:
    candidate_doc = load(candidate_path)
    if candidate_doc.get("inference_performed") is not False:
        raise ValueError("Candidate manifest must prove that inference was not performed")
    if candidate_doc.get("outcomes_loaded") is not False:
        raise ValueError("Candidate manifest must prove that outcomes were not loaded")
    positions = candidate_doc.get("positions") or []
    if len(positions) != 2:
        raise ValueError("Expected exactly two unresolved T07 positions")

    dispositions: list[dict[str, Any]] = []
    for position in positions:
        source_slug = slug(str(position["source_instance_id"]))
        candidate_slug = slug(str(position["candidate_instance_id"]))
        base = ROOT / "artifacts/protocol_amendments/candidates/full" / source_slug
        exact = sorted((base / str(position["condition"]) / candidate_slug).glob("*.screen.json"))
        other = sorted(base.glob(f"*/{candidate_slug}/*.screen.json"))
        if exact:
            raise ValueError(
                f"Exact frozen screen exists for {position['original_run_id']}; refusing exclusion"
            )
        if not other:
            raise ValueError(
                "No frozen technical-screen evidence exists for "
                f"{position['candidate_instance_id']}"
            )
        dispositions.append(
            {
                **position,
                "decision": "GOVERNED_TECHNICAL_EXCLUSION",
                "reason_code": "NO_EXACT_FROZEN_CONDITION_SCREEN_AND_NEW_INFERENCE_FORBIDDEN",
                "exact_condition_screen_paths": [],
                "nonmatching_condition_screen_paths": [
                    path.relative_to(ROOT).as_posix() for path in other
                ],
                "inference_performed": False,
                "outcomes_loaded": False,
                "counts_as_agent_failure": False,
                "replacement_executed": False,
            }
        )
    return {
        "schema_version": 1,
        "status": "GOVERNED_TECHNICAL_EXCLUSION",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tranche_id": "T07",
        "decision_rule": (
            "Use only an exact frozen model-agent-condition technical screen; when none exists "
            "and new inference is forbidden, fail closed as a governed technical exclusion."
        ),
        "outcome_independent": True,
        "inference_performed": False,
        "outcomes_loaded": False,
        "cross_repository_fallback": False,
        "dispositions": dispositions,
        "input_hashes": {
            candidate_path.relative_to(ROOT).as_posix(): sha256(candidate_path),
        },
    }


def apply(payload: dict[str, Any], artifact_path: Path) -> None:
    artifact_hash = sha256(artifact_path)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    for item in payload["dispositions"]:
        record_path = ROOT / "artifacts/runs" / item["original_run_id"] / "run_record.json"
        record = load(record_path)
        if record.get("status") != "protocol_exclusion":
            raise ValueError(f"Unexpected run status for {item['original_run_id']}")
        if record.get("protocol_exclusion_governance"):
            raise ValueError(f"Governance already exists for {item['original_run_id']}")
        archive = (
            ROOT
            / "artifacts/protocol_amendments/amendment04_governance_archive"
            / hashlib.sha256(item["original_run_id"].encode()).hexdigest()[:16]
            / stamp
        )
        archive.mkdir(parents=True)
        shutil.copy2(record_path, archive / "run_record.before.json")
        record["protocol_exclusion_governance"] = {

            "status": "GOVERNED_TECHNICAL_EXCLUSION",
            "classification": "TECHNICAL_EXCLUSION_CONTEXT_ELIGIBILITY_UNAVAILABLE",
            "reason_code": item["reason_code"],
            "counts_as_agent_failure": False,
            "counts_as_resolved_success": False,
            "missingness": "structural_not_missing_at_random",
            "reconciliation_artifact": artifact_path.relative_to(ROOT).as_posix(),
            "reconciliation_sha256": artifact_hash,
            "outcome_independent": True,
            "inference_performed": False,
        }
        temporary = record_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temporary.replace(record_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    candidate_path = (ROOT / args.candidates).resolve()
    out = (ROOT / args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    payload = build(candidate_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out.with_suffix(out.suffix + ".sha256").write_text(
        f"{sha256(out)}  {out.name}\n", encoding="utf-8"
    )
    if args.apply:
        apply(payload, out)
    print(json.dumps({"status": payload["status"], "dispositions": len(payload["dispositions"])}))


if __name__ == "__main__":
    main()
