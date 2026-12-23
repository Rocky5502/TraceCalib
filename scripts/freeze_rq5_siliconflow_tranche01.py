"""Materialize the first bounded SiliconFlow tranche from frozen design inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import yaml

AMENDMENT = Path("artifacts/protocol_amendments/rq5-api-cn-siliconflow-family-breadth-v1.json")
SMOKE = AMENDMENT.with_suffix(".smoke-acceptance.json")
CONDITIONS = Path("artifacts/study_condition_manifest.amendment02.json")
CONDITIONS_SHA256 = "97bdaf92c39eba478e5d87394c40519b216260c5ababcc17ed7b89297d1d7bb8"


def checked_bytes(path: Path, expected: str | None = None) -> tuple[bytes, str]:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if expected is None:
        expected = Path(f"{path}.sha256").read_text(encoding="utf-8-sig").split()[0]
    if actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data, actual


def freeze(root: Path) -> dict[str, Any]:
    amendment_bytes, amendment_hash = checked_bytes(root / AMENDMENT)
    amendment = json.loads(amendment_bytes)
    smoke_bytes, smoke_hash = checked_bytes(root / SMOKE)
    smoke = json.loads(smoke_bytes)
    if (
        amendment["status"] != "FROZEN_SMOKE_PASSED_BOUNDED_TRANCHE_REQUIRED"
        or smoke["amendment_id"] != amendment["amendment_id"]
        or smoke["status"] != "PASS"
        or smoke["calls"] != 6
        or not smoke["exact_identity"]
        or not smoke["common_feature_contract"]
        or smoke["study_cells_executed"] != 0
        or smoke["sealed_test_outcomes_accessed"]
        or smoke["main_extension_authorized_to_scale"]
        or smoke["audit_sha256"] != amendment["compatibility_smoke"]["audit_sha256"]
    ):
        raise ValueError("SiliconFlow smoke acceptance does not bind the extension")
    checked_bytes(root / smoke["audit"], smoke["audit_sha256"])
    design = amendment["design"]
    task_bytes, task_hash = checked_bytes(
        root / design["task_source"], design["task_source_sha256"]
    )
    task_source = json.loads(task_bytes)
    tasks = task_source["tasks"]
    ids = {row["instance_id"] for row in tasks}
    if len(tasks) != len(ids) or len(ids) != design["task_count"]:
        raise ValueError("Frozen task census is incomplete or duplicated")
    task = min(tasks, key=lambda row: row["instance_id"])
    condition_bytes, conditions_hash = checked_bytes(root / CONDITIONS, CONDITIONS_SHA256)
    condition_manifest = json.loads(condition_bytes)
    task_conditions = [
        row for row in condition_manifest["tasks"] if row["instance_id"] == task["instance_id"]
    ]
    if (
        condition_manifest["status"] != "HUMAN_VALIDATED_FROZEN"
        or condition_manifest["gold_changed_files_used"]
        or len(task_conditions) != 1
        or any(
            condition != "clean" and not task_conditions[0].get(condition)
            for condition in design["conditions"]
        )
    ):
        raise ValueError("First frozen task lacks the required condition material")

    pricing_path = amendment["cost_policy"]["pricing_snapshot"]
    pricing_bytes, pricing_hash = checked_bytes(root / pricing_path)
    pricing = yaml.safe_load(pricing_bytes)
    ceiling = amendment["cost_policy"]["first_balanced_tranche_hard_ceiling_cny"]
    if pricing["currency"] != "CNY" or pricing["budget"][
        "first_balanced_tranche_hard_ceiling_cny"
    ] != ceiling:
        raise ValueError("Pricing snapshot differs from the bounded-tranche ceiling")

    models = {row["family"]: row["requested_model"] for row in amendment["models"]}
    tranche_id = "rq5-siliconflow-tranche-01-balanced-18"
    cells = [
        {
            "run_id": f"{tranche_id}-{family}-{agent}-{condition}-{task['instance_id']}",
            "instance_id": task["instance_id"],
            "repository": task["repo"],
            "base_commit": task["base_commit"],
            "family": family,
            "model_id": models[family],
            "agent": agent,
            "condition": condition,
            "temperature": design["temperature"],
            "replicate": 0,
        }
        for family, agent, condition in product(
            sorted(models), sorted(design["agents"]), sorted(design["conditions"])
        )
    ]
    if (
        len(cells) != 18
        or len({cell["run_id"] for cell in cells}) != 18
        or len(cells) * len(tasks) * design["replicates"] != design["planned_cells"]
        or set(models.values()) != set(pricing["models"])
    ):
        raise ValueError("Expected a balanced first-task tranche of 18 cells")

    return {
        "schema_version": "rq5-siliconflow-bounded-tranche-v1",
        "status": "FROZEN_PREFLIGHT_REQUIRED",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "tranche_id": tranche_id,
        "amendment_id": amendment["amendment_id"],
        "scientific_role": amendment["scientific_role"],
        "original_api_main_membership": False,
        "selection_rule": "first lexicographic task ID in the frozen 30-task list",
        "cell_count": len(cells),
        "provider": amendment["provider"],
        "models": models,
        "request_max_completion_tokens": design["max_tokens"],
        "cost_ceiling_cny": ceiling,
        "frozen_input_sha256": {
            str(AMENDMENT.as_posix()): amendment_hash,
            str(SMOKE.as_posix()): smoke_hash,
            smoke["audit"]: smoke["audit_sha256"],
            design["task_source"]: task_hash,
            CONDITIONS.as_posix(): conditions_hash,
            pricing_path: pricing_hash,
        },
        "fallback_allowed": False,
        "study_cells_executed": 0,
        "study_outcomes_read": False,
        "scale_allowed": False,
        "prelaunch_requirements": [
            "authenticated catalog lists all exact frozen models",
            "manifest-bound exact-model runners for both agents",
            "public-only inputs and ignored raw traces",
            "persistent per-attempt usage ledger and hard per-request cost guard",
            "repository secret scan",
        ],
        "scale_gate": [
            "all 18 cells terminal with accepted traces",
            "schema-valid reconstructable traces and all four black-box checkpoints",
            "exact model identity, complete cost ledger, harness results, and no duplicates",
            "separate provider and infrastructure dispositions",
        ],
        "cells": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = (json.dumps(freeze(args.repo), indent=2) + "\n").encode()
    sidecar = Path(f"{args.out}.sha256")
    if args.out.exists() or sidecar.exists():
        raise FileExistsError("Refusing to overwrite a frozen tranche or its hash")
    with args.out.open("xb") as handle:
        handle.write(data)
    with sidecar.open("x", encoding="utf-8") as handle:
        handle.write(hashlib.sha256(data).hexdigest() + "\n")


if __name__ == "__main__":
    main()
