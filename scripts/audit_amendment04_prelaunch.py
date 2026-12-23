from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(
    *,
    plan_path: Path,
    protocol_path: Path,
    tasks_path: Path,
    conditions_path: Path,
    structure_root: Path,
    secret_scan_path: Path | None = None,
    accepted_manifest_path: Path | None = None,
) -> dict[str, Any]:
    plan = _load(plan_path)
    protocol = _load(protocol_path)
    tasks = _load(tasks_path)
    conditions = _load(conditions_path)
    requested = int((plan.get("tranche_selection") or {}).get("requested_cells", -1))
    selected = list(plan.get("cells") or [])[: max(requested, 0)]
    task_partition = {
        str(row["instance_id"]): str(row["partition"])
        for row in tasks.get("tasks") or []
    }
    strata = Counter(
        (str(row["model_key"]), str(row["agent_id"]), str(row["condition"]))
        for row in selected
    )
    run_ids = [str(row["run_id"]) for row in selected]
    physical_instances = list(dict.fromkeys(str(row["instance_id"]) for row in selected))
    logical_instances = list(
        (plan.get("tranche_selection") or {}).get("logical_task_ids") or physical_instances
    )
    blockers: list[str] = []
    if protocol.get("status") != "FROZEN" or protocol.get("candidate_blockers"):
        blockers.append("Amendment 04 is not cleanly frozen")
    if requested < 18 or requested % 18:
        blockers.append("Selection is not a positive number of balanced 18-cell task blocks")
    if len(selected) != requested or len(set(run_ids)) != requested:
        blockers.append("Selected cells are incomplete or duplicated")
    expected_task_blocks = requested // 18 if requested > 0 else 0
    if (
        len(logical_instances) != expected_task_blocks
        or any(count != expected_task_blocks for count in strata.values())
        or len(strata) != 18
    ):
        blockers.append("Selection is not composed of complete balanced 18-cell task blocks")
    if any(
        task_partition.get(instance_id) not in {"train", "calibration"}
        for instance_id in logical_instances
    ):
        blockers.append("T06 contains a sealed TEST task")
    if conditions.get("status") != "HUMAN_VALIDATED_FROZEN":
        blockers.append("Condition manifest is not human-validated and frozen")
    missing_structures = sorted(
        instance_id
        for instance_id in {
            str(row["instance_id"]) for row in selected if row["agent_id"] == "agentless"
        }
        if not (structure_root / f"{instance_id}.json").is_file()
    )
    if missing_structures:
        blockers.append("T06 has missing Agentless structures")
    expected_inputs = {
        "tasks_sha256": _sha256(tasks_path),
        "conditions_sha256": _sha256(conditions_path),
        "protocol_sha256": _sha256(protocol_path),
    }
    if any((plan.get("inputs") or {}).get(key) != value for key, value in expected_inputs.items()):
        blockers.append("T06 plan input hash drift")
    implementation = protocol.get("implementation") or {}
    implementation_hashes_match = all(
        _sha256(Path(spec["path"])) == str(spec["sha256"])
        for spec in implementation.values()
        if isinstance(spec, dict) and spec.get("path") and spec.get("sha256")
    )
    if not implementation_hashes_match:
        blockers.append("Frozen Amendment-04 implementation hash drift")
    guard = protocol.get("agentless_staged_context_guard") or {}
    if guard.get("comparison") != "serialized_input_tokens <= 12000":
        blockers.append("Frozen inclusive guard predicate drift")
    secret_scan = _load(secret_scan_path) if secret_scan_path else None
    if secret_scan is not None and not secret_scan.get("passed"):
        blockers.append("Prelaunch secret scan failed")
    accepted = _load(accepted_manifest_path) if accepted_manifest_path else None
    accepted_overlap = sorted(
        set(run_ids).intersection(str(value) for value in (accepted or {}).get("run_ids", []))
    )
    if accepted_overlap:
        blockers.append("Selection repeats already accepted run IDs")

    return {
        "schema_version": 1,
        "audit_id": "swebench-core-v1.5-amendment-04-progressive-prelaunch",
        "status": "PASS" if not blockers else "BLOCKED",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "launch_permitted": not blockers,
        "outcome_artifacts_loaded": False,
        "requested_cells": len(selected),
        "unique_run_ids": len(set(run_ids)),
        "task_blocks": len(logical_instances),
        "physical_instance_ids": len(physical_instances),
        "partitions": dict(
            Counter(task_partition.get(item, "missing") for item in logical_instances)
        ),
        "model_agent_condition_strata": len(strata),
        "per_stratum": sorted(set(strata.values())),
        "agentless_structures_missing": missing_structures,
        "implementation_hashes_match": implementation_hashes_match,
        "guard_comparison": guard.get("comparison"),
        "secret_scan_pass": secret_scan.get("passed") if secret_scan else None,
        "accepted_run_id_overlap": accepted_overlap,
        "blockers": blockers,
        "inputs": {
            plan_path.as_posix(): _sha256(plan_path),
            protocol_path.as_posix(): _sha256(protocol_path),
            tasks_path.as_posix(): _sha256(tasks_path),
            conditions_path.as_posix(): _sha256(conditions_path),
            **(
                {secret_scan_path.as_posix(): _sha256(secret_scan_path)}
                if secret_scan_path
                else {}
            ),
            **(
                {accepted_manifest_path.as_posix(): _sha256(accepted_manifest_path)}
                if accepted_manifest_path
                else {}
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen Amendment-04 T06 prelaunch inputs")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument(
        "--structure-root", type=Path, default=Path("data/cache/agentless_structures")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--secret-scan", type=Path)
    parser.add_argument("--accepted-manifest", type=Path)
    args = parser.parse_args()
    result = audit(
        plan_path=args.plan,
        protocol_path=args.protocol,
        tasks_path=args.tasks,
        conditions_path=args.conditions,
        structure_root=args.structure_root,
        secret_scan_path=args.secret_scan,
        accepted_manifest_path=args.accepted_manifest,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "requested_cells", "blockers")}))
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
