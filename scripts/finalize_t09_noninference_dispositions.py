"""Govern T09 terminal non-inference dispositions without outcome access."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
INFRA_RUN_ID = (
    "study-mistral-7b-instruct-v03-agentless-clean-seed-20260825-"
    "django-django-16661"
)
RECOVERED_TEST_PATH = "tests/modeladmin/tests.py"


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guard_stops(run_dir: Path) -> list[dict[str, Any]]:
    return [
        row
        for row in (
            json.loads(line)
            for line in (run_dir / "agentless_context_guard.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
        if row.get("event") == "request_guard_decision"
        and row.get("phase") == "downstream"
        and row.get("allowed") is False
    ]


def build(audit_path: Path, plan_path: Path, protocol_path: Path) -> dict[str, Any]:
    audit, plan, protocol = map(load, (audit_path, plan_path, protocol_path))
    if audit.get("status") != "FAIL" or plan.get("tranche_id") != "T09":
        raise ValueError("Expected the immutable pre-governance T09 FAIL audit")
    if protocol.get("status") != "FROZEN" or not protocol.get("no_outcome_selection"):
        raise ValueError("Amendment-04 protocol is not frozen/outcome-independent")
    selected = set((plan.get("tranche_selection") or {}).get("run_ids") or [])
    guard = audit.get("amendment04_guard") or {}
    stopped = sorted(guard.get("provisional_stops_requiring_governance") or [])
    excluded = sorted(guard.get("provisional_exclusion_run_ids") or [])
    if len(stopped) != 4 or stopped != excluded:
        raise ValueError("Expected exactly four matching T09 provisional guard stops")

    dispositions: list[dict[str, Any]] = []
    for run_id in stopped:
        if run_id not in selected:
            raise ValueError(f"Guard stop is outside frozen T09: {run_id}")
        run_dir = ROOT / "artifacts/runs" / run_id
        record = load(run_dir / "run_record.json")
        if record.get("status") != "protocol_exclusion":
            raise ValueError(f"Unexpected guard-stop status for {run_id}")
        metadata = record.get("agentless_context_guard") or {}
        if metadata.get("technical_exclusion") is not True:
            raise ValueError(f"Missing technical-exclusion marker for {run_id}")
        stops = _guard_stops(run_dir)
        if not stops:
            raise ValueError(f"No preserved downstream guard stop for {run_id}")
        dispositions.append(
            {
                "run_id": run_id,
                "original_status": "protocol_exclusion",
                "decision": "GOVERNED_TECHNICAL_EXCLUSION",
                "classification": "TECHNICAL_EXCLUSION_CONTEXT_CAP",
                "reason_code": "FROZEN_CONTEXT_CAP_EXCEEDED_AND_NEW_INFERENCE_FORBIDDEN",
                "stop_input_tokens": [row.get("input_tokens") for row in stops],
                "counts_as_agent_failure": False,
                "replacement_executed": False,
            }
        )

    if INFRA_RUN_ID not in selected:
        raise ValueError("Expected T09 infrastructure candidate is outside the frozen plan")
    infra_dir = ROOT / "artifacts/runs" / INFRA_RUN_ID
    infra = load(infra_dir / "run_record.json")
    native = load(infra_dir / "native_trajectory.json")
    localization = native.get("localization") or {}
    if (
        infra.get("status") != "infrastructure_failure_rerunnable"
        or infra.get("infrastructure_reason") != "AssertionError: file not found"
        or infra.get("wrapper_file_path_recovery") is not True
        or localization.get("found_files") != [RECOVERED_TEST_PATH]
        or localization.get("wrapper_file_path_recovery") is not True
    ):
        raise ValueError("T09 infrastructure candidate does not match the frozen diagnosis")
    dispositions.append(
        {
            "run_id": INFRA_RUN_ID,
            "original_status": "infrastructure_failure_rerunnable",
            "decision": "GOVERNED_TECHNICAL_EXCLUSION",
            "classification": "TECHNICAL_EXCLUSION_ADAPTER_RECOVERY_FILTER_MISMATCH",
            "reason_code": "UNFILTERED_WRAPPER_RECOVERY_REINTRODUCED_AGENTLESS_EXCLUDED_TEST_PATH",
            "recovered_path": RECOVERED_TEST_PATH,
            "observed_exception": infra["infrastructure_reason"],
            "counts_as_agent_failure": False,
            "replacement_executed": False,
        }
    )
    evidence_paths = [
        ROOT / "scripts/run_agentless_single.py",
        ROOT / "external/Agentless/agentless/fl/localize.py",
        ROOT / "external/Agentless/agentless/util/preprocess_data.py",
        infra_dir / "run_record.json",
        infra_dir / "native_trajectory.json",
        infra_dir / "agentless_context_guard.jsonl",
    ]
    return {
        "schema_version": 1,
        "status": "GOVERNED_TECHNICAL_EXCLUSIONS",
        "tranche_id": "T09",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "decision_rule": (
            "Preserve pre-response context-cap stops and the deterministic adapter recovery/filter "
            "mismatch as structural technical exclusions when new inference is forbidden."
        ),
        "outcome_independent": True,
        "outcomes_loaded": False,
        "inference_performed": False,
        "test_partition_accessed": False,
        "cross_repository_fallback": False,
        "dispositions": dispositions,
        "diagnosis": {
            "root_cause": (
                "The wrapper recovered a test path from the unfiltered cached structure after "
                "Agentless removed test files; downstream get_repo_files then failed closed on "
                "that excluded path."
            ),
            "agentless_failure": False,
            "adapter_instrumentation_failure": True,
            "new_inference_required_for_recovery": True,
        },
        "input_hashes": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in [audit_path, plan_path, protocol_path, *evidence_paths]
        },
    }


def apply(payload: dict[str, Any], artifact_path: Path) -> None:
    artifact_hash = sha256(artifact_path)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    for item in payload["dispositions"]:
        record_path = ROOT / "artifacts/runs" / item["run_id"] / "run_record.json"
        record = load(record_path)
        if record.get("status") != item["original_status"] or record.get(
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
        record["status"] = "protocol_exclusion"
        guard = record.setdefault("agentless_context_guard", {})
        guard["technical_exclusion"] = True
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
