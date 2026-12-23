"""Prepare the balanced CloudRouter tranche and verify inputs without sending a request."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

from scripts.derive_rq5_cloudrouter_runners import AGENTLESS, CORE, MINI, derive
from scripts.rq5_cloudrouter_agent_wiring import AUTHORIZATION, PREPARED_STATE, SELECTION
from scripts.rq5_cloudrouter_wire import ORIGIN, ROUTES
from scripts.run_rq5_siliconflow_offline_harness import HARNESS_INPUTS

FROZEN = Path("artifacts/frozen")
BASE = FROZEN / "rq5_api_execution_protocol.json"
PARENT = FROZEN / "rq5_api_main_protocol.deepseek-canonical-endpoint.smoke-passed.v1.json"
PARENT_TRANCHE = FROZEN / "rq5_api_main_tranche01.json"
CONDITIONS = Path("artifacts/study_condition_manifest.amendment02.json")
ROUTE_EVIDENCE = SELECTION.with_name("cloudrouter_prospective_routes.20261214.json")
PREPARATION = PREPARED_STATE / "prepared"


def read(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def write_new(path: Path, value: dict) -> str:
    raw = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def verify_selection(selection: dict, original: dict) -> dict[str, str]:
    cells = selection["cells"]
    originals = {cell["run_id"]: cell for cell in original["cells"]}
    source_ids = {cell["source_cell_id"] for cell in cells}
    if (
        selection["status"] != "PROSPECTIVE_SELECTION_ONLY_LAUNCH_BLOCKED"
        or selection["origin"] != ORIGIN or selection["hard_ceiling_cny"] != 424.96
        or selection["cross_provider_fallback"] != "forbidden"
        or len(cells) != selection["cell_count"] or len(cells) != 24
        or len({cell["run_id"] for cell in cells}) != 24 or source_ids != set(originals)
        or any(cell["run_id"] in originals for cell in cells)
    ):
        raise ValueError("Prospective selection is outside the frozen 24-cell tranche")
    models: dict[str, str] = {}
    for cell in cells:
        parent = originals[cell["source_cell_id"]]
        same_fields = set(parent) - {"run_id", "model_id"}
        if any(cell[key] != parent[key] for key in same_fields):
            raise ValueError("An inherited task or experimental setting changed")
        model = cell["model_id"]
        if model not in ROUTES or cell["path"] != ROUTES[model][0]:
            raise ValueError("A prospective cell has an unexpected route")
        if models.setdefault(cell["family"], model) != model:
            raise ValueError("A family is assigned multiple models")
    pairs = {(cell["family"], cell["agent"], cell["condition"]) for cell in cells}
    if set(models.values()) != set(ROUTES) or pairs != set(product(
        original["families"], original["agents"], original["conditions"],
    )):
        raise ValueError("The family × agent × condition census is incomplete")
    return models


def prepare(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("Preparation exists. Preserve it and check its hashes.")
    selection, selection_hash = read(SELECTION)
    original, original_hash = read(PARENT_TRANCHE)
    routes, route_hash = read(ROUTE_EVIDENCE)
    parent, parent_hash = read(PARENT)
    base, base_hash = read(BASE)
    if (
        original["protocol_sha256"] != parent_hash
        or selection["input_sha256"][PARENT_TRANCHE.as_posix()] != original_hash
        or selection["input_sha256"][ROUTE_EVIDENCE.as_posix()] != route_hash
        or parent["total_cells"] != 912
        or base["status"] != "FROZEN"
        or base["budget"]["hard_ceiling_cny"] != selection["hard_ceiling_cny"]
    ):
        raise ValueError("An inherited protocol or budget binding changed")
    inputs = selection["input_sha256"] | {
        PARENT_TRANCHE.as_posix(): original_hash,
        PARENT.as_posix(): parent_hash,
        BASE.as_posix(): base_hash,
        CONDITIONS.as_posix(): base["input_sha256"][CONDITIONS.as_posix()],
    } | HARNESS_INPUTS
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != h for p, h in inputs.items()):
        raise ValueError("Cost-independent input hashes changed")
    models = verify_selection(selection, original)
    if models != {family: entry["exact_model_id"] for family, entry in routes["routes"].items()}:
        raise ValueError("Model assignments differ from the approved prospective route inventory")
    task = original["instance_id"]
    image_path = Path("artifacts/images") / f"{task}.json"
    image, image_hash = read(image_path)
    if image["instance_id"] != task or not image["manifest_digest"].startswith("sha256:"):
        raise ValueError("Target task has no pinned verifier image")
    runners = path / "derived"
    runner_hashes = derive(Path.cwd(), runners)
    contract = base | {
        "protocol_id": selection["tranche_id"],
        "models": models,
        "request_contract": parent["request_contract"],
        "accepted_returned_model_ids": {family: [model] for family, model in models.items()},
        "gateway": {"base_url": ORIGIN + "/v1", "no_model_substitution": True},
        "main_scope": base["main_scope"] | {
            "instance_ids": [task], "conditions": original["conditions"],
        },
        "cloudrouter_launch_sha256": None,
    }
    contract_path = path / "dry_contract.json"
    contract_hash = write_new(contract_path, contract)
    commands = []
    for cell in selection["cells"]:
        family, run_id = cell["family"], cell["run_id"]
        if cell["agent"] == "mini_swe_agent":
            args = [str(runners / MINI), task, family]
        else:
            args = [str(runners / AGENTLESS), family, "--instance-id", task,
                    "--core-runner", str(runners / CORE)]
        args += ["--run-id", run_id, "--condition", cell["condition"]]
        commands.append({"run_id": run_id, "agent_argv_head": args})
    plan = {
        "schema_version": 1,
        "status": "DRY_PLAN_ONLY",
        "selection_sha256": selection_hash,
        "input_sha256": inputs | {image_path.as_posix(): image_hash},
        "runner_sha256": runner_hashes,
        "dry_contract_sha256": contract_hash,
        "verifier_image": image["local_harness_image"],
        "verifier_image_id": image["manifest_digest"],
        "cells": commands,
        "required_live_authorization": AUTHORIZATION.as_posix(),
        "hard_ceiling_cny": selection["hard_ceiling_cny"],
        "generations_attempted": 0,
    }
    plan_hash = write_new(path / "dry_plan.json", plan)
    return {"status": plan["status"], "planned": len(commands), "plan_sha256": plan_hash,
            "generations_attempted": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(prepare(PREPARATION)))


if __name__ == "__main__":
    main()
