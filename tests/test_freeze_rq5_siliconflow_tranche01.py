from __future__ import annotations

import shutil
from itertools import product
from pathlib import Path

import pytest

from scripts.freeze_rq5_siliconflow_tranche01 import AMENDMENT, checked_bytes, freeze

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("artifacts/frozen/rq5_siliconflow_tranche01.json")


def test_frozen_tranche_reproduces_every_scientific_field() -> None:
    import json

    manifest_bytes, _ = checked_bytes(ROOT / MANIFEST)
    frozen = json.loads(manifest_bytes)
    assert freeze(ROOT) | {"frozen_at_utc": frozen["frozen_at_utc"]} == frozen
    cells = frozen["cells"]
    assert len({cell["run_id"] for cell in cells}) == len(cells) == 18
    assert {cell["instance_id"] for cell in cells} == {"astropy__astropy-13236"}
    assert {(cell["family"], cell["agent"], cell["condition"]) for cell in cells} == set(
        product(
            ("deepseek", "glm", "qwen"),
            ("agentless", "mini_swe_agent"),
            ("ambiguous_specification", "clean", "retrieval_degradation"),
        )
    )
    assert frozen["cost_ceiling_cny"] == 100
    assert frozen["request_max_completion_tokens"] == 1024
    assert frozen["study_cells_executed"] == 0
    assert not frozen["original_api_main_membership"]
    assert not frozen["fallback_allowed"]
    assert not frozen["scale_allowed"]


def test_freeze_rejects_changed_amendment_before_reading_other_inputs(tmp_path: Path) -> None:
    amendment = tmp_path / AMENDMENT
    amendment.parent.mkdir(parents=True)
    sidecar = Path(f"{AMENDMENT}.sha256")
    shutil.copyfile(ROOT / sidecar, tmp_path / sidecar)
    amendment.write_bytes((ROOT / AMENDMENT).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        freeze(tmp_path)
