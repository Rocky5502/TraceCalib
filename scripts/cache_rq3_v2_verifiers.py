"""Stage only frozen V2 verifier assets in a cache separate from agent inputs."""

from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from cache_rq3_v2_prompts import ASSETS, COHORT, UPSTREAM, git_blob
from preflight_rq3_pro_v2_verifier import ASSETS as CONTROL_ASSETS

CACHE = Path("artifacts/private/rq3_v2/cohort_verifiers")
RECEIPT = Path("artifacts/audits/rq3_v2_cohort_verifier_cache.json")
FILES = tuple(path for path in CONTROL_ASSETS if path.startswith("tests/"))
MAX_BYTES = 16 * 1024**2


def stage_file(target: Path, url: str, expected: str) -> dict:
    if target.exists():
        body = target.read_bytes()
    else:
        body_buffer = bytearray()
        with httpx.stream("GET", url, timeout=25) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                body_buffer.extend(chunk)
                if len(body_buffer) > MAX_BYTES:
                    raise ValueError(f"Oversized verifier asset: {target}")
        body = bytes(body_buffer)
    if len(body) > MAX_BYTES or git_blob(body) != expected:
        raise ValueError(f"Verifier asset did not match its frozen Git blob: {target}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = NamedTemporaryFile(dir=target.parent, delete=False)
        temp = Path(pending.name)
        try:
            with pending:
                pending.write(body)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    return {"git_blob": expected, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}


def stage_verifiers(cohort_path: Path, asset_path: Path, cache: Path) -> dict:
    cohort_bytes = cohort_path.read_bytes()
    cohort_hash = hashlib.sha256(cohort_bytes).hexdigest()
    cohort = json.loads(cohort_bytes)
    inventory = json.loads(asset_path.read_bytes())
    revision = cohort["verifier_revision"]
    if (
        cohort["status"] != "COHORT_FROZEN_EXECUTION_PENDING"
        or inventory["cohort_sha256"] != cohort_hash
        or inventory["upstream_revision"] != revision
        or inventory["hash_algorithm"] != "git_sha1_blob"
        or not re.fullmatch(r"[0-9a-f]{40}", revision)
    ):
        raise ValueError("Verifier scope does not match the frozen cohort")
    ids = [task["instance_id"] for task in cohort["tasks"]]
    assets = inventory["assets"]
    if not ids or len(ids) != len(assets) or set(ids) != set(assets):
        raise ValueError("Frozen verifier asset census differs")

    jobs = []
    for task in ids:
        if not re.fullmatch(r"instance_[A-Za-z0-9_-]+", task):
            raise ValueError("Unexpected task identifier in frozen cohort")
        for asset in FILES:
            digest = assets[task].get(asset, "")
            if not re.fullmatch(r"[0-9a-f]{40}", digest):
                raise ValueError(f"Missing or invalid frozen Git blob for {task}/{asset}")
            jobs.append((task, asset, digest))

    def fetch(job: tuple[str, str, str]) -> dict:
        task, asset, digest = job
        url = f"{UPSTREAM}/{revision}/v2/tasks/{task}/{asset}"
        return stage_file(cache / task / asset, url, digest)

    entries: dict[str, dict] = {task: {} for task in ids}
    with ThreadPoolExecutor(max_workers=6) as executor:
        for (task, asset, _), receipt in zip(jobs, executor.map(fetch, jobs), strict=True):
            entries[task][asset] = receipt
    return {
        "status": "VERIFIED_LOCAL_VERIFIER_ASSETS_ONLY",
        "cohort_sha256": cohort_hash,
        "upstream_revision": revision,
        "task_count": len(ids),
        "asset_count": len(jobs),
        "gold_fetched": False,
        "entries": entries,
    }


if __name__ == "__main__":
    result = stage_verifiers(COHORT, ASSETS, CACHE)
    serialized = json.dumps(result, indent=2) + "\n"
    if RECEIPT.exists():
        if RECEIPT.read_text(encoding="utf-8") != serialized:
            raise ValueError("Verified cache differs from the immutable receipt")
    else:
        with RECEIPT.open("x", encoding="utf-8", newline="\n") as output:
            output.write(serialized)
    print(f"{result['asset_count']} verifier assets verified for {result['task_count']} tasks")
