"""Verify one cached cohort image without starting an agent or running benchmark tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from scripts.preflight_rq3_pro_v2_checkpoint import BASE, IMAGE, docker, start_isolated

COHORT = Path("artifacts/protocol_amendments/rq3-pro-v2-cohort-v1.json")
REPOSITORY = "ghcr.io/scaleapi/swe-bench_pro-v2"


def verify(instance_id: str) -> dict:
    cohort_bytes = COHORT.read_bytes()
    tasks = json.loads(cohort_bytes)["tasks"]
    [task] = [row for row in tasks if row["instance_id"] == instance_id]
    image = f"{REPOSITORY}@{task['image_digest']}"
    if not re.fullmatch(IMAGE, image) or task["status"] != "DIGEST_VERIFIED":
        raise ValueError("The image is outside the screened, frozen cohort")
    [info] = json.loads(docker("image", "inspect", image))
    if image not in info["RepoDigests"] or (info["Os"], info["Architecture"]) != ("linux", "amd64"):
        raise ValueError("Cached image manifest or platform differs from the frozen task")
    with ExitStack() as stack:
        cid = start_isolated(stack, image)
        cwd, sha = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        if cwd not in {"/app", "/testbed"} or sha != task["base_commit"]:
            raise ValueError("The container does not hold the frozen clean repository checkout")
    return {
        "status": "PASS_CACHED_COHORT_IMAGE_ONLY", "verified_at_utc": datetime.now(UTC).isoformat(),
        "cohort_sha256": hashlib.sha256(cohort_bytes).hexdigest(), "instance_id": instance_id,
        "image": image, "daemon_image_id": info["Id"], "platform": "linux/amd64",
        "daemon_version": docker("version", "--format", "{{.Server.Version}}"),
        "compressed_manifest_layer_bytes": task["compressed_layer_bytes"],
        "checkout": cwd, "base_commit": sha, "network_disabled": True,
        "tests_executed": 0, "model_calls": 0, "study_cells": 0,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("instance_id")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        raise SystemExit("Image already has a verification receipt")
    receipt = verify(args.instance_id)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(receipt, indent=2) + "\n")
    print(receipt["status"])
