"""Govern T12 terminal dispositions without model inference or outcome access."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_GUARD_STOPS = 5
AGENT_FAILURE_RUN = (
    "study-mistral-7b-instruct-v03-agentless-clean-seed-20260827-django-django-16661"
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guard_stops(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "agentless_context_guard.jsonl"
    return [
        row
        for row in (
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        )
        if row.get("event") == "request_guard_decision"
        and row.get("phase") == "downstream"
        and row.get("allowed") is False
    ]


def _build(audit_path: Path, plan_path: Path, protocol_path: Path) -> dict[str, Any]:
    audit = _load(audit_path)
    plan = _load(plan_path)
    protocol = _load(protocol_path)
    if audit.get("status") != "FAIL" or plan.get("tranche_id") != "T12":
        raise ValueError("Expected frozen initial T12 FAIL audit")
    if protocol.get("status") != "FROZEN" or not protocol.get("no_outcome_selection"):
        raise ValueError("Amendment 04 is not frozen outcome-independently")
    selected = set((plan.get("tranche_selection") or {}).get("run_ids") or [])
    guard = audit.get("amendment04_guard") or {}
    stopped = sorted(guard.get("provisional_stops_requiring_governance") or [])
    if len(stopped) != EXPECTED_GUARD_STOPS:
        raise ValueError("Expected exactly five T12 context-cap stops")
    if AGENT_FAILURE_RUN not in selected:
        raise ValueError("Expected T12 agent-failure candidate is outside the frozen tranche")
    evidence = [audit_path, plan_path, protocol_path]
    dispositions: list[dict[str, Any]] = []
    for run_id in stopped:
        run_dir = ROOT / "artifacts/runs" / run_id
        record_path = run_dir / "run_record.json"
        guard_path = run_dir / "agentless_context_guard.jsonl"
        record = _load(record_path)
        stops = _guard_stops(run_dir)
        tokens = [row.get("input_tokens") for row in stops]
        if (
            record.get("status") != "protocol_exclusion"
            or not stops
            or any(not isinstance(value, int) or value <= 12_000 for value in tokens)
        ):
            raise ValueError(f"Invalid context-cap evidence: {run_id}")
        dispositions.append(
            {
                "run_id": run_id,
                "decision": "GOVERNED_TECHNICAL_EXCLUSION",
                "classification": "TECHNICAL_EXCLUSION_CONTEXT_CAP",
                "stop_input_tokens": tokens,
                "counts_as_agent_failure": False,
            }
        )
        evidence.extend([record_path, guard_path])

    candidate_dir = ROOT / "artifacts/runs" / AGENT_FAILURE_RUN
    candidate_path = candidate_dir / "run_record.json"
    prediction_path = candidate_dir / "prediction.json"
    record = _load(candidate_path)
    prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
    metadata = record.get("agentless_context_guard") or {}
    if (
        record.get("status") != "infrastructure_failure_rerunnable"
        or record.get("infrastructure_reason") != "AssertionError: file not found"
        or metadata.get("selected_files") != ["tests/modeladmin/tests.py"]
        or int(record.get("confidence_probe_count", 0)) != 4
        or str(prediction[0].get("model_patch") or "")
    ):
        raise ValueError("T12 agent-failure evidence changed or is incomplete")
    dispositions.append(
        {
            "run_id": AGENT_FAILURE_RUN,
            "decision": "VALID_AGENT_FAILURE",
            "classification": "AGENT_SELECTED_UNUSABLE_LOCALIZATION_PATH",
            "reason_code": "MODEL_OUTPUT_FILE_PATH_REJECTED_BY_AGENTLESS_PROCESS_LOC",
            "selected_files": metadata["selected_files"],
            "empty_submission": True,
            "counts_as_agent_failure": True,
            "harness_evaluation_required": True,
        }
    )
    evidence.extend([candidate_path, prediction_path])
    return {
        "schema_version": 1,
        "status": "FROZEN_OUTCOME_BLIND_DISPOSITIONS",
        "tranche_id": "T12",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "outcome_independent": True,
        "outcomes_loaded": False,
        "model_inference_performed": False,
        "test_partition_accessed": False,
        "cross_repository_fallback": False,
        "dispositions": dispositions,
        "input_hashes": {path.relative_to(ROOT).as_posix(): _sha(path) for path in evidence},
    }


def _apply(payload: dict[str, Any], artifact: Path) -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    artifact_hash = _sha(artifact)
    for item in payload["dispositions"]:
        record_path = ROOT / "artifacts/runs" / item["run_id"] / "run_record.json"
        record = _load(record_path)
        archive = (
            ROOT
            / "artifacts/protocol_amendments/amendment04_governance_archive"
            / hashlib.sha256(item["run_id"].encode()).hexdigest()[:16]
            / stamp
        )
        archive.mkdir(parents=True)
        shutil.copy2(record_path, archive / "run_record.before.json")
        provenance = {
            "reconciliation_artifact": artifact.relative_to(ROOT).as_posix(),
            "reconciliation_sha256": artifact_hash,
            "outcome_independent": True,
            "model_inference_performed": False,
            "test_partition_accessed": False,
        }
        if item["decision"] == "GOVERNED_TECHNICAL_EXCLUSION":
            record["protocol_exclusion_governance"] = provenance | {
                "status": "GOVERNED_TECHNICAL_EXCLUSION",
                "classification": item["classification"],
                "counts_as_agent_failure": False,
                "missingness": "structural_not_missing_at_random",
            }
        else:
            record["status"] = "completed_valid_agent_failure"
            record["infrastructure_reason"] = None
            record["noninference_reconciliation"] = provenance | {
                "status": "VALID_AGENT_FAILURE",
                "classification": item["classification"],
                "reason_code": item["reason_code"],
                "counts_as_agent_failure": True,
                "harness_evaluation_required": True,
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
    output = (ROOT / args.out).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    payload = _build(
        *((ROOT / value).resolve() for value in (args.audit, args.plan, args.protocol))
    )
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    output.with_suffix(".json.sha256").write_text(
        f"{_sha(output)}  {output.name}\n", encoding="utf-8"
    )
    if args.apply:
        _apply(payload, output)
    print(json.dumps({"status": payload["status"], "count": len(payload["dispositions"])}))


if __name__ == "__main__":
    main()
