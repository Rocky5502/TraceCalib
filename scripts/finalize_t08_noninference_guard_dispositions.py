"""Govern T08 context-guard stops without new inference or outcome access."""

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
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(audit_path: Path, plan_path: Path, protocol_path: Path) -> dict[str, Any]:
    audit, plan, protocol = map(load, (audit_path, plan_path, protocol_path))
    if audit.get("status") != "FAIL" or plan.get("tranche_id") != "T08":
        raise ValueError("Expected the frozen, pre-governance T08 FAIL audit")
    if protocol.get("status") != "FROZEN" or not protocol.get("no_outcome_selection"):
        raise ValueError("Amendment-04 protocol is not frozen/outcome-independent")
    guard = audit.get("amendment04_guard") or {}
    stopped = sorted(guard.get("provisional_stops_requiring_governance") or [])
    excluded = sorted(guard.get("provisional_exclusion_run_ids") or [])
    if not stopped or stopped != excluded:
        raise ValueError("T08 provisional stop/exclusion sets must match and be nonempty")
    selected = set((plan.get("tranche_selection") or {}).get("run_ids") or [])
    dispositions: list[dict[str, Any]] = []
    for run_id in stopped:
        if run_id not in selected:
            raise ValueError(f"Guard stop is outside frozen T08: {run_id}")
        run_dir = ROOT / "artifacts/runs" / run_id
        record = load(run_dir / "run_record.json")
        if record.get("status") != "protocol_exclusion":
            raise ValueError(f"Unexpected status for {run_id}")
        metadata = record.get("agentless_context_guard") or {}
        if metadata.get("technical_exclusion") is not True:
            raise ValueError(f"Missing technical-exclusion marker for {run_id}")
        if record.get("protocol_exclusion_governance"):
            raise ValueError(f"Governance already exists for {run_id}")
        events = [
            json.loads(line)
            for line in (run_dir / "agentless_context_guard.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        stops = [
            row
            for row in events
            if row.get("event") == "request_guard_decision"
            and row.get("phase") == "downstream"
            and row.get("allowed") is False
        ]
        if not stops:
            raise ValueError(f"No preserved downstream guard stop for {run_id}")
        dispositions.append(
            {
                "run_id": run_id,
                "decision": "GOVERNED_TECHNICAL_EXCLUSION",
                "classification": "TECHNICAL_EXCLUSION_CONTEXT_CAP",
                "reason_code": "FROZEN_CONTEXT_CAP_EXCEEDED_AND_NEW_INFERENCE_FORBIDDEN",
                "stop_input_tokens": [row.get("input_tokens") for row in stops],
                "counts_as_agent_failure": False,
                "counts_as_resolved_success": False,
                "replacement_executed": False,
            }
        )
    return {
        "schema_version": 1,
        "status": "GOVERNED_TECHNICAL_EXCLUSION",
        "tranche_id": "T08",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "decision_rule": (
            "Preserve frozen guard stops as structural technical exclusions when the "
            "operator forbids additional inference; do not inspect outcomes or substitute tasks."
        ),
        "outcome_independent": True,
        "outcomes_loaded": False,
        "inference_performed": False,
        "cross_repository_fallback": False,
        "dispositions": dispositions,
        "input_hashes": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in (audit_path, plan_path, protocol_path)
        },
    }


def apply(payload: dict[str, Any], artifact_path: Path) -> None:
    artifact_hash = sha256(artifact_path)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    for item in payload["dispositions"]:
        record_path = ROOT / "artifacts/runs" / item["run_id"] / "run_record.json"
        record = load(record_path)
        if record.get("status") != "protocol_exclusion" or record.get(
            "protocol_exclusion_governance"
        ):
            raise ValueError(f"Refusing changed record: {item['run_id']}")
        archive = (
            ROOT
            / "artifacts/protocol_amendments/amendment04_governance_archive"
            / hashlib.sha256(item["run_id"].encode()).hexdigest()[:16]
            / stamp
        )
        archive.mkdir(parents=True)
        shutil.copy2(record_path, archive / "run_record.before.json")
        record["protocol_exclusion_governance"] = {
            "status": "GOVERNED_TECHNICAL_EXCLUSION",
            "classification": item["classification"],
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
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    paths = [(ROOT / value).resolve() for value in (args.audit, args.plan, args.protocol)]
    out = (ROOT / args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    payload = build(*paths)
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
