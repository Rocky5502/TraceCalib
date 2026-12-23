"""Cache the frozen V2 agent prompts without fetching hidden tests or solutions."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

COHORT = Path("artifacts/protocol_amendments/rq3-pro-v2-cohort-v1.json")
ASSETS = Path("artifacts/audits/rq3_v2_cohort_asset_hashes.json")
CACHE = Path("artifacts/private/rq3_v2/agent_prompts")
RECEIPT = Path("artifacts/audits/rq3_v2_agent_prompt_cache.json")
UPSTREAM = "https://raw.githubusercontent.com/scaleapi/SWE-bench_Pro-os"


def git_blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def cache_prompts() -> dict:
    cohort_bytes = COHORT.read_bytes()
    cohort_hash = hashlib.sha256(cohort_bytes).hexdigest()
    cohort = json.loads(cohort_bytes)
    assets = json.loads(ASSETS.read_bytes())
    revision = cohort["verifier_revision"]
    if (
        assets["cohort_sha256"] != cohort_hash
        or assets["upstream_revision"] != revision
        or cohort["status"] != "COHORT_FROZEN_EXECUTION_PENDING"
    ):
        raise ValueError("Prompt scope does not match the frozen cohort")
    ids = [row["instance_id"] for row in cohort["tasks"]]
    if set(ids) != assets["assets"].keys() or len(ids) != len(set(ids)):
        raise ValueError("Frozen prompt asset census differs")
    CACHE.mkdir(parents=True, exist_ok=True)

    def fetch(task: str) -> dict:
        expected = assets["assets"][task]["instruction.md"]
        if Path(task).name != task or any(c in task for c in ("/", "\\", "?")):
            raise ValueError("Unexpected task identifier in frozen cohort")
        target = CACHE / f"{task}.md"
        if target.exists():
            body = target.read_bytes()
        else:
            response = httpx.get(
                f"{UPSTREAM}/{revision}/v2/tasks/{task}/instruction.md", timeout=16,
            )
            response.raise_for_status()
            body = response.content
        if not body.strip() or git_blob(body) != expected:
            raise ValueError(f"Prompt hash mismatch for {task}")
        if not target.exists():
            pending = target.with_suffix(".tmp")
            with pending.open("xb") as stream:
                stream.write(body)
            os.replace(pending, target)
        return {
            "instance_id": task, "git_blob": expected,
            "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body),
        }

    with ThreadPoolExecutor(max_workers=6) as executor:
        entries = list(executor.map(fetch, ids))
    return {
        "status": "VERIFIED_AGENT_VISIBLE_PROMPTS",
        "cohort_sha256": cohort_hash,
        "upstream_revision": revision,
        "prompt_count": len(entries),
        "gold_or_hidden_tests_fetched": False,
        "entries": entries,
    }


if __name__ == "__main__":
    result = cache_prompts()
    with RECEIPT.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"{result['prompt_count']} frozen agent prompts verified")
