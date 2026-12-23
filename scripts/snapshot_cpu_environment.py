#!/usr/bin/env python3
"""Capture a secret-free, GPU-free CPU/toolchain environment snapshot."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def _version(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return (result.stdout or result.stderr).splitlines()[0].strip()


def build(output: Path, tectonic: Path) -> dict:
    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "scope": "cpu_and_document_toolchain_only_no_gpu_probe",
        "platform": platform.platform(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "git": _version(["git", "--version"]),
        "docker_cli": _version(["docker", "--version"]),
        "tectonic": _version([str(tectonic), "--version"]),
        "tectonic_executable": tectonic.as_posix(),
        "pdfinfo": _version(["pdfinfo", "-v"]),
        "gpu_queried": False,
        "test_partition_accessed": False,
        "secrets_recorded": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/audits/cpu_environment_snapshot.json")
    )
    parser.add_argument("--tectonic", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.tectonic), indent=2))


if __name__ == "__main__":
    main()
