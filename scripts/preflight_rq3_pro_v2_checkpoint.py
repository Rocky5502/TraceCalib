"""Verify two isolated restores from a scratch checkpoint on a pinned V2 image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

IMAGE = r"ghcr\.io/scaleapi/swe-bench_pro-v2@sha256:[0-9a-f]{64}"
BASE = (
    "set -eu; test ! -e /tests/test.sh; test ! -e /solution/gold_patch.diff; "
    "for path in /app /testbed; do "
    'if [ -e "$path/.git" ]; then printf "%s\\n" "$path"; cd "$path"; break; fi; '
    "done; git rev-parse HEAD; test -z \"$(git status --porcelain)\""
)
PREPARE = (
    "set -eu; umask 077; "
    "test ! -e .tracecalib_checkpoint_probe; test ! -e .tracecalib_branch_probe; "
    "printf 'index state\\n' > .tracecalib_checkpoint_probe; "
    "git add -f -- .tracecalib_checkpoint_probe; "
    "printf 'worktree state\\n' >> .tracecalib_checkpoint_probe; "
    "printf 'branch untouched\\n' > .tracecalib_branch_probe"
)
READ = (
    "set -eu; git rev-parse HEAD; git diff --cached --binary -- .tracecalib_checkpoint_probe; "
    "git diff --binary -- .tracecalib_checkpoint_probe; cat .tracecalib_branch_probe"
)
DOCKER_EXECUTABLE = os.environ.get("TRACE_CALIB_RQ3_DOCKER_EXECUTABLE", "docker")


def docker(*args: str, timeout: int = 45, check: bool = True) -> str:
    return subprocess.run(
        [DOCKER_EXECUTABLE, *args],
        check=check,
        capture_output=True,
        encoding="utf-8",
        timeout=timeout,
    ).stdout.strip()


def start_isolated(stack: ExitStack, image: str) -> str:
    name = "tracecalib-rq3-v2-" + uuid4().hex
    stack.callback(docker, "container", "rm", "-f", name, check=False)
    cid = docker(
        "run", "-d", "--pull=never", "--name", name, "--network=none",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--entrypoint=/bin/bash",
        image, "-c", "exec sleep 10m",
    )
    isolation = docker(
        "inspect",
        "--format",
        "{{.HostConfig.NetworkMode}} {{len .Mounts}} {{.HostConfig.Privileged}}",
        cid,
    )
    if isolation != "none 0 false":
        raise RuntimeError("Probe requires a network-disabled, unmounted, unprivileged container")
    return cid


def probe(image: str, base_commit: str) -> dict:
    if not re.fullmatch(IMAGE, image) or not re.fullmatch(r"[0-9a-f]{40}", base_commit):
        raise ValueError("Supply an official V2 image digest and the pinned checkout SHA")
    image_id = docker("image", "inspect", "--format", "{{.Id}}", image)
    engine_version = docker("version", "--format", "{{.Server.Version}}")
    with ExitStack() as stack:
        source = start_isolated(stack, image)
        base_state = docker("exec", source, "/bin/bash", "-c", BASE).splitlines()
        if base_state not in (["/app", base_commit], ["/testbed", base_commit]):
            raise RuntimeError("Expected a clean checkout at the pinned base SHA")
        cwd = base_state[0]

        def inside(cid: str, command: str) -> str:
            return docker("exec", "-w", cwd, cid, "/bin/bash", "-c", command)

        inside(source, PREPARE)
        checkpoint = inside(source, READ)
        snapshot = docker("commit", source, timeout=180)
        # A separate stack removes descendants before disposing of their image.
        with ExitStack() as children:
            children.callback(docker, "image", "rm", snapshot)
            first = start_isolated(children, snapshot)
            second = start_isolated(children, snapshot)
            if inside(first, READ) != checkpoint or inside(second, READ) != checkpoint:
                raise RuntimeError("Branch restoration changed the checkpoint state")
            inside(first, "printf 'branch modified\\n' > .tracecalib_branch_probe")
            if inside(first, READ) == checkpoint or inside(second, READ) != checkpoint:
                raise RuntimeError("Independent modification was not confined to the first branch")
        fresh = start_isolated(stack, image)
        if docker("exec", fresh, "/bin/bash", "-c", BASE).splitlines() != base_state:
            raise RuntimeError("Pristine image changed after snapshotting")

    return {
        "status": "PASS_CHECKPOINT_FILESYSTEM_ONLY",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "image": image,
        "image_id": image_id,
        "docker_server_version": engine_version,
        "workdir": cwd,
        "base_commit": base_commit,
        "checkpoint_probe_sha256": hashlib.sha256(checkpoint.encode()).hexdigest(),
        "isolated_restores": 2,
        "index_and_worktree_match": True,
        "branch_mutation_isolated": True,
        "pristine_image_unchanged": True,
        "model_calls": 0,
        "study_cells": 0,
        "benchmark_verifier_run": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("audit output already exists")
    result = probe(args.image, args.base_commit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as receipt:
        receipt.write(json.dumps(result, indent=2) + "\n")
    print(result["status"])


if __name__ == "__main__":
    main()
