"""Run admitted Llama task blocks sequentially, stopping at the first failed gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.continue_rq5_llama_mini import paths

LOCK = Path("artifacts/private/rq5_llama_mini/orchestration/batch.lock")


def checkpoint(path: Path, title: str) -> None:
    subprocess.run(["git", "add", "--", path.as_posix()], check=True)
    subprocess.run(["git", "diff", "--cached", "--check", "--", path.as_posix()], check=True)
    with TemporaryDirectory(prefix="tracecalib-llama-scan-") as tmp:
        subprocess.run([
            sys.executable, "scripts/secret_scan_repository.py", "--repo", ".",
            "--out", str(Path(tmp) / "scan.json"),
        ], check=True)
    subprocess.run(["git", "commit", "--only", "-m", title, "--", path.as_posix()], check=True)


def run(first: int, last: int) -> None:
    lock = LOCK.open("x", encoding="utf-8")
    try:
        with lock:
            lock.write(json.dumps({"pid": os.getpid(), "first": first, "last": last}) + "\n")
        for batch in range(first, last + 1):
            freeze, audit, runs = paths(batch)
            if any(path.exists() for path in (freeze, audit, runs)):
                raise RuntimeError(f"Reconcile existing artifacts for Llama block {batch}")
            command = [
                sys.executable, "-m", "scripts.continue_rq5_llama_mini", "--batch", str(batch),
            ]
            subprocess.run([*command, "--freeze"], check=True)
            frozen_sha = hashlib.sha256(freeze.read_bytes()).hexdigest()
            checkpoint(freeze, f"Freeze Llama Mini-SWE block {batch}")
            subprocess.run([*command, "--execute", frozen_sha], check=True)
            receipt = json.loads(audit.read_bytes())
            if receipt["manifest_sha256"] != frozen_sha:
                raise RuntimeError(f"Manifest mismatch for Llama block {batch}")
            checkpoint(audit, f"Record terminal Llama Mini-SWE block {batch}")
            if receipt["status"] != "PASS" or receipt["accepted"] != 3:
                raise RuntimeError(f"Stop scaling after Llama block {batch} failed acceptance")
    finally:
        LOCK.unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--last", type=int, required=True)
    args = cli.parse_args()
    if args.first < 3 or args.last < args.first or args.last - args.first >= 5:
        cli.error("Select one to five consecutive post-gate blocks")
    run(args.first, args.last)
