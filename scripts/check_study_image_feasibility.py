from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ACCEPT = "application/vnd.docker.distribution.manifest.v2+json"


async def fetch_one(
    client: httpx.AsyncClient, semaphore: asyncio.Semaphore, instance_id: str
) -> dict[str, Any]:
    repository = f"epoch-research/swe-bench.eval.x86_64.{instance_id}"
    source_image = f"ghcr.io/{repository}:latest"
    async with semaphore:
        for attempt in range(1, 4):
            try:
                token_response = await client.get(
                    "https://ghcr.io/token",
                    params={"scope": f"repository:{repository}:pull"},
                )
                token_response.raise_for_status()
                token = token_response.json()["token"]
                manifest_response = await client.get(
                    f"https://ghcr.io/v2/{repository}/manifests/latest",
                    headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT},
                )
                manifest_response.raise_for_status()
                raw = manifest_response.content
                digest = manifest_response.headers.get("Docker-Content-Digest", "")
                computed = f"sha256:{hashlib.sha256(raw).hexdigest()}"
                manifest = manifest_response.json()
                layers = manifest.get("layers", [])
                valid = (
                    manifest.get("schemaVersion") == 2
                    and digest == computed
                    and bool(manifest.get("config", {}).get("digest"))
                    and bool(layers)
                )
                return {
                    "instance_id": instance_id,
                    "source_image": source_image,
                    "available": valid,
                    "manifest_digest": digest,
                    "manifest_media_type": manifest.get("mediaType"),
                    "compressed_content_bytes": int(
                        manifest.get("config", {}).get("size", 0)
                        + sum(int(layer.get("size", 0)) for layer in layers)
                    ),
                    "attempts": attempt,
                    "error_type": None,
                }
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                if attempt == 3:
                    return {
                        "instance_id": instance_id,
                        "source_image": source_image,
                        "available": False,
                        "manifest_digest": None,
                        "manifest_media_type": None,
                        "compressed_content_bytes": None,
                        "attempts": attempt,
                        "error_type": type(exc).__name__,
                    }
                await asyncio.sleep(2 ** (attempt - 1))
    raise AssertionError("unreachable")


async def run(tasks: list[str], concurrency: int) -> list[dict[str, Any]]:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(30, connect=20)
    async with httpx.AsyncClient(timeout=timeout, limits=limits, follow_redirects=True) as client:
        semaphore = asyncio.Semaphore(concurrency)
        rows = await asyncio.gather(*(fetch_one(client, semaphore, task) for task in tasks))
    return sorted(rows, key=lambda row: row["instance_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Check GHCR manifest availability for study tasks")
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.candidate.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/study_image_feasibility.candidate.json")
    )
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()

    task_manifest = json.loads(args.tasks.read_text(encoding="utf-8"))
    task_ids = [str(row["instance_id"]) for row in task_manifest["tasks"]]
    rows = asyncio.run(run(task_ids, args.concurrency))
    passed = sum(bool(row["available"]) for row in rows)
    known_bytes = sum(int(row["compressed_content_bytes"] or 0) for row in rows)
    payload = {
        "schema_version": 1,
        "status": "PASS" if passed == len(rows) else "BLOCKED",
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "task_manifest_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
        "task_count": len(rows),
        "available_count": passed,
        "unavailable_count": len(rows) - passed,
        "sum_per_image_compressed_bytes_before_layer_deduplication": known_bytes,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"status={payload['status']} available={passed}/{len(rows)} "
        f"pre_dedup_gib={known_bytes / 1024**3:.2f}"
    )
    if passed != len(rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
