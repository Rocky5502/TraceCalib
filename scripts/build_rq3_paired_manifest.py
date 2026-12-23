"""Build an outcome-blind candidate manifest for paired RQ3 reruns."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from tracecalib.control.rq3 import FrozenPolicy, Partition, PolicyName, build_paired_rerun_manifest


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_policies(path: Path) -> list[FrozenPolicy]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("status") != "FROZEN":
        raise ValueError("RQ3 policy parameters must be FROZEN before manifest generation")
    policies: list[FrozenPolicy] = []
    for item in raw.get("frozen_policies") or []:
        partitions = tuple(Partition(value) for value in item.get("tuned_on_partitions") or [])
        policies.append(
            FrozenPolicy(
                PolicyName(item["name"]),
                dict(item.get("parameters") or {}),
                tuned_on_partitions=partitions,
                calibration_artifact_sha256=item.get("calibration_artifact_sha256"),
            )
        )
    if not policies:
        raise ValueError("frozen_policies cannot be empty")
    return policies


def build(
    plan_path: Path,
    task_manifest_path: Path,
    policy_config_path: Path,
    protocol_path: Path,
) -> dict[str, Any]:
    plan = _load_json(plan_path)
    tasks = _load_json(task_manifest_path)
    protocol = _load_json(protocol_path)
    if protocol.get("status") != "FROZEN" or protocol.get("candidate_blockers"):
        raise ValueError("SWE-bench core protocol is not frozen and blocker-free")
    task_partitions = {
        str(task["instance_id"]): Partition(str(task["partition"]))
        for task in tasks.get("tasks") or []
    }
    return build_paired_rerun_manifest(
        list(plan.get("cells") or []),
        load_frozen_policies(policy_config_path),
        task_partitions=task_partitions,
        protocol_freeze_id=str(protocol["freeze_id"]),
        source_manifest_sha256=_sha256(plan_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.plan, args.tasks, args.policies, args.protocol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    keys = ("status", "source_run_count", "paired_cell_count")
    print(json.dumps({key: manifest[key] for key in keys}))


if __name__ == "__main__":
    main()
