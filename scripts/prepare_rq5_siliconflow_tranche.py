"""Prepare the private SiliconFlow tranche execution contracts without model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
import yaml

from scripts.derive_rq5_siliconflow_runners import AGENTLESS, CORE, MINI, derive
from scripts.freeze_rq5_siliconflow_tranche01 import CONDITIONS, checked_bytes, freeze
from scripts.rq5_siliconflow_agent_wiring import MANIFEST, STATE
from scripts.rq5_siliconflow_transport import PRICING
from tracecalib.instrumentation.redaction import redact_text
from tracecalib.pilot.conditions import apply_condition, retrieval_parameters

BASE = Path("artifacts/frozen/rq5_api_execution_protocol.json")
BASE_SHA256 = "5b53fdcb1c232ec339184347e2d82a1f66668064ec6edc26d5eff7d3561e4e93"
DATASET = Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet")
PUBLIC_FIELDS = ["instance_id", "problem_statement", "repo", "base_commit", "version"]
PREPARATION = STATE / "prepared_v2"


def validate_public_inputs(
    source: Path,
    cells: list[dict[str, Any]],
    conditions: dict[str, Any],
) -> None:
    for instance_id in {cell["instance_id"] for cell in cells}:
        rows = parquet.read_table(
            source, columns=PUBLIC_FIELDS, filters=[("instance_id", "=", instance_id)]
        ).to_pylist()
        if len(rows) != 1:
            raise ValueError("Frozen task must identify exactly one public dataset row")
        instance = rows[0]
        for cell in (row for row in cells if row["instance_id"] == instance_id):
            if (instance["repo"], instance["base_commit"]) != (
                cell["repository"],
                cell["base_commit"],
            ):
                raise ValueError("Public row differs from the frozen repository or revision")
            transformed, metadata = apply_condition(instance, cell["condition"], conditions)
            retrieval_parameters(metadata, cell["agent"])
            prompt = transformed["problem_statement"]
            if not prompt or redact_text(prompt) != prompt:
                raise ValueError("Frozen public prompt is empty or matches a credential pattern")


def harden_structure(data: bytes, cell: dict[str, Any], image: str) -> None:
    metadata = json.loads(data)
    if (
        set(metadata) != {"instance_id", "repo", "base_commit", "source_image", "structure"}
        or (
            metadata["instance_id"],
            metadata["repo"],
            metadata["base_commit"],
            metadata["source_image"],
        )
        != (cell["instance_id"], cell["repository"], cell["base_commit"], image)
        or not isinstance(metadata["structure"], dict)
        or not metadata["structure"]
    ):
        raise ValueError("Agentless structure lacks exact public repository provenance")


def agent_contract(
    base: dict[str, Any], cell: dict[str, Any], manifest: dict[str, Any], digest: str
) -> dict[str, Any]:
    return {
        "status": "FROZEN",
        "protocol_id": manifest["amendment_id"],
        "siliconflow_tranche_sha256": digest,
        "provider_accessed_at_utc": "2026-11-25T10:12:56Z",
        "models": {cell["family"]: cell["model_id"]},
        "accepted_returned_model_ids": {cell["family"]: [cell["model_id"]]},
        "gateway": {"base_url": "http://127.0.0.1:9/v1"},
        "main_scope": {
            key: base["main_scope"][key]
            for key in ("step_limit", "wall_time_limit_seconds", "operational_constraints")
        }
        | {"instance_ids": [cell["instance_id"]], "conditions": [cell["condition"]]},
        "request_contract": {"max_tokens": manifest["request_max_completion_tokens"]},
        "budget": {"hard_ceiling_cny": manifest["cost_ceiling_cny"]},
    }


def command_for(cell: dict[str, Any], contract: Path) -> list[str]:
    adapters = PREPARATION / "adapters"
    if cell["agent"] == "mini_swe_agent":
        runner = adapters / MINI
        arguments = [cell["instance_id"], cell["family"]]
    elif cell["agent"] == "agentless":
        runner = adapters / AGENTLESS
        arguments = [
            cell["family"],
            "--instance-id",
            cell["instance_id"],
            "--core-runner",
            (adapters / CORE).as_posix(),
        ]
    else:
        raise ValueError("Unsupported agent in frozen tranche")
    return [
        "env",
        "PYTHONPATH=src:.",
        "LITELLM_LOCAL_MODEL_COST_MAP=True",
        ".venv-agents-wsl/bin/python",
        runner.as_posix(),
        *arguments,
        "--run-id",
        cell["run_id"],
        "--condition",
        cell["condition"],
        "--freeze",
        contract.as_posix(),
        "--output-root",
        (STATE / "runs").as_posix(),
        "--key-file",
        (PREPARATION / "local_placeholder.txt").as_posix(),
        "--pricing",
        (PREPARATION / "trace_pricing.json").as_posix(),
        "--ledger",
        (STATE / "trace_calls.csv").as_posix(),
    ]


def write_json(path: Path, payload: object) -> str:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def prepare(root: Path, distribution: str) -> dict[str, Any]:
    manifest_bytes, digest = checked_bytes(root / MANIFEST)
    manifest = json.loads(manifest_bytes)
    if freeze(root) | {"frozen_at_utc": manifest["frozen_at_utc"]} != manifest:
        raise ValueError("Stored tranche differs from the deterministic frozen design")
    base_bytes, _ = checked_bytes(root / BASE, BASE_SHA256)
    base = json.loads(base_bytes)
    condition_bytes, _ = checked_bytes(
        root / CONDITIONS, manifest["frozen_input_sha256"][CONDITIONS.as_posix()]
    )
    conditions = json.loads(condition_bytes)
    checked_bytes(root / DATASET, conditions["dataset_sha256"])
    cells = manifest["cells"]
    validate_public_inputs(root / DATASET, cells, conditions)

    cell = cells[0]
    instance_id = cell["instance_id"]
    image_rel = Path("artifacts/images") / f"{instance_id}.json"
    image = json.loads((root / image_rel).read_bytes())
    observed = subprocess.run(
        [
            "wsl.exe",
            "-d",
            distribution,
            "--exec",
            "docker",
            "image",
            "inspect",
            image["local_harness_image"],
            "--format",
            "{{.Id}}",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    ).stdout.strip()
    if observed != image["manifest_digest"]:
        raise ValueError("Cached benchmark image differs from the pinned identity")
    structure_rel = Path("data/cache/agentless_structures") / f"{instance_id}.json"
    structure = (root / structure_rel).read_bytes()
    harden_structure(structure, cell, image["local_harness_image"])
    structure_hash = hashlib.sha256(structure).hexdigest()
    costs = yaml.safe_load(
        checked_bytes(root / PRICING, manifest["frozen_input_sha256"][PRICING])[0]
    )
    trace_rates = {
        model: {
            "input_per_million": entry["budget_guard_rate"]["input"],
            "output_per_million": entry["budget_guard_rate"]["output"],
            "currency": "CNY",
        }
        for model, entry in costs["models"].items()
    }

    private = root / PREPARATION
    private.mkdir(parents=True, exist_ok=False)
    hashes = derive(root, private / "adapters")
    with (private / "local_placeholder.txt").open("x", encoding="utf-8") as writer:
        writer.write("tracecalib-loopback-only-placeholder\n")
    trace_pricing_hash = write_json(
        private / "trace_pricing.json",
        {"models": trace_rates, "usd_to_cny_budget_rate": 7.2},
    )
    commands = []
    for cell in cells:
        contract_path = PREPARATION / f"{cell['run_id']}.json"
        contract = agent_contract(base, cell, manifest, digest)
        contract_hash = write_json(root / contract_path, contract)
        commands.append(
            {
                "run_id": cell["run_id"],
                "contract_sha256": contract_hash,
                "wsl_argv": command_for(cell, contract_path),
            }
        )
    metadata = {
        "status": "PREPARED_DRY_RUN",
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "tranche_sha256": digest,
        "public_data_columns": PUBLIC_FIELDS,
        "dataset_sha256": conditions["dataset_sha256"],
        "agentless_structure_sha256": structure_hash,
        "image_id": observed,
        "adapter_source_sha256": hashes,
        "trace_pricing_sha256": trace_pricing_hash,
        "cost_authority": "manifest-bound SQLite reservations and reported usage",
        "distribution": distribution,
        "cell_count": len(commands),
        "study_cells_executed": 0,
        "billable_calls": 0,
        "outcome_columns_loaded": False,
        "commands": commands,
    }
    plan = private / "launch_plan.json"
    plan_hash = write_json(plan, metadata)
    return {
        "status": metadata["status"],
        "cell_count": len(commands),
        "billable_calls": 0,
        "plan": (PREPARATION / "launch_plan.json").as_posix(),
        "plan_sha256": plan_hash,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    args = parser.parse_args()
    print(json.dumps(prepare(Path.cwd(), args.distribution)))


if __name__ == "__main__":
    main()
