import json
from pathlib import Path

import pytest

from scripts.derive_rq5_siliconflow_runners import AGENTLESS, CORE, MINI
from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes
from scripts.prepare_rq5_siliconflow_tranche import (
    BASE,
    BASE_SHA256,
    agent_contract,
    command_for,
    harden_structure,
)
from scripts.rq5_siliconflow_agent_wiring import MANIFEST

ROOT = Path(__file__).resolve().parents[1]


def test_commands_use_exact_cells_and_disable_legacy_gateway() -> None:
    raw, digest = checked_bytes(ROOT / MANIFEST)
    manifest = json.loads(raw)
    base = json.loads(checked_bytes(ROOT / BASE, BASE_SHA256)[0])
    for cell in manifest["cells"]:
        contract = agent_contract(base, cell, manifest, digest)
        command = command_for(cell, Path("private-contract.json"))
        assert contract["siliconflow_tranche_sha256"] == digest
        assert contract["models"] == {cell["family"]: cell["model_id"]}
        assert contract["main_scope"]["instance_ids"] == [cell["instance_id"]]
        assert contract["main_scope"]["conditions"] == [cell["condition"]]
        assert contract["request_contract"]["max_tokens"] == 1024
        assert contract["gateway"]["base_url"] == "http://127.0.0.1:9/v1"
        assert command[command.index("--run-id") + 1] == cell["run_id"]
        assert command[command.index("--condition") + 1] == cell["condition"]
        assert command[command.index("--freeze") + 1] == "private-contract.json"
        if cell["agent"] == "mini_swe_agent":
            assert Path(command[4]).name == MINI and "--core-runner" not in command
        else:
            assert Path(command[4]).name == AGENTLESS
            assert Path(command[command.index("--core-runner") + 1]).name == CORE


def test_structure_must_match_public_checkout() -> None:
    cell = json.loads((ROOT / MANIFEST).read_bytes())["cells"][0]
    image_id = "public-offline-fixture"
    structure = {
        "instance_id": cell["instance_id"],
        "repo": cell["repository"],
        "base_commit": cell["base_commit"],
        "source_image": image_id,
        "structure": {"public.py": {}},
    }
    harden_structure(json.dumps(structure).encode(), cell, image_id)
    with pytest.raises(ValueError, match="provenance"):
        harden_structure(json.dumps(structure | {"test_patch": ""}).encode(), cell, image_id)
    with pytest.raises(ValueError, match="provenance"):
        harden_structure(json.dumps(structure | {"base_commit": "other"}).encode(), cell, image_id)
