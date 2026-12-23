from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def test_verifier_cache_uses_only_pinned_tests(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import cache_rq3_v2_verifiers as verifier_cache

    cohort = tmp_path / "cohort.json"
    inventory = tmp_path / "inventory.json"
    cache = tmp_path / "cohort_verifiers"
    revision = "a" * 40
    instance = "instance_repo__fixture"
    cohort.write_text(json.dumps({
        "status": "COHORT_FROZEN_EXECUTION_PENDING",
        "verifier_revision": revision,
        "tasks": [{"instance_id": instance}],
    }), encoding="utf-8")
    content = b"fixture\n"
    blob = verifier_cache.git_blob(content)
    extra_assets = ("solution/gold_patch.diff", "instruction.md")
    assets = dict.fromkeys((*verifier_cache.FILES, *extra_assets), blob)
    receipt = {
        "cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        "upstream_revision": revision,
        "hash_algorithm": "git_sha1_blob",
        "assets": {instance: assets},
    }
    inventory.write_text(json.dumps(receipt), encoding="utf-8")
    for name in verifier_cache.FILES:
        target = cache / instance / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Verified cache should not make network requests")

    monkeypatch.setattr(verifier_cache.httpx, "stream", unexpected_download)
    staged = verifier_cache.stage_verifiers(cohort, inventory, cache)
    assert set(staged["entries"][instance]) == set(verifier_cache.FILES)
    assert staged["asset_count"] == 5
    assert staged["gold_fetched"] is False

    (cache / instance / "tests/config.json").write_bytes(b"corrupted\n")
    with pytest.raises(ValueError, match="did not match its frozen Git blob"):
        verifier_cache.stage_verifiers(cohort, inventory, cache)

    assets.pop("tests/config.json")
    inventory.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or invalid frozen Git blob"):
        verifier_cache.stage_verifiers(cohort, inventory, cache)
