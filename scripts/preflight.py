from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def run(cmd: list[str]) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        return {"available": False, "returncode": None, "output": None, "error": repr(exc)}
    raw = proc.stdout or proc.stderr
    text = None
    if raw:
        for encoding in ("utf-8", "utf-16-le", sys.getdefaultencoding()):
            try:
                candidate = raw.decode(encoding).replace("\x00", "").strip()
            except UnicodeDecodeError:
                continue
            if candidate:
                text = candidate
                break
    return {
        "available": True,
        "returncode": proc.returncode,
        "output": text,
        "error": None,
    }


def gpu_inventory() -> list[dict[str, str]]:
    query = "index,name,memory.total,driver_version,compute_cap"
    result = run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    output = result["output"] if result["returncode"] == 0 else None
    if not isinstance(output, str):
        return []
    rows = []
    for line in output.splitlines():
        values = [item.strip() for item in line.split(",")]
        if len(values) >= 5:
            rows.append(
                {
                    "index": values[0],
                    "name": values[1],
                    "memory_mib": values[2],
                    "driver": values[3],
                    "compute_capability": values[4],
                }
            )
    return rows


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def disk_inventory() -> dict[str, int | str]:
    root = Path.cwd().anchor or os.path.abspath(os.sep)
    usage = shutil.disk_usage(root)
    return {
        "volume": root,
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", default="artifacts/machine_manifest.json")
    args = parser.parse_args()

    docker = run(["docker", "version", "--format", "{{json .}}"])
    wsl_version = run(["wsl", "--version"])
    wsl_distros = run(["wsl", "--list", "--quiet"])
    wsl_installed = bool(wsl_distros["returncode"] == 0 and wsl_distros["output"])
    manifest: dict[str, Any] = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "python": sys.version,
        "cpu": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "system_ram_bytes": None,
        "disk": disk_inventory(),
        "gpu": gpu_inventory(),
        "tools": {
            name: {"executable": shutil.which(name), "present": bool(shutil.which(name))}
            for name in ["git", "docker", "nvidia-smi", "wsl", "gh", "hf"]
        },
        "docker": {
            "cli_present": bool(shutil.which("docker")),
            "server_reachable": docker["returncode"] == 0,
            "version_output": docker["output"] if docker["returncode"] == 0 else None,
        },
        "wsl": {
            "executable_present": bool(shutil.which("wsl")),
            "installed": wsl_installed,
            "version": wsl_version["output"] if wsl_installed else None,
            "distributions": wsl_distros["output"].splitlines() if wsl_installed else [],
        },
        "packages": {
            name: package_version(name)
            for name in [
                "tracecalib-se",
                "torch",
                "transformers",
                "accelerate",
                "huggingface-hub",
                "datasets",
                "pandas",
                "pyarrow",
            ]
        },
    }
    try:
        import psutil

        manifest["system_ram_bytes"] = psutil.virtual_memory().total
    except Exception:
        pass
    try:
        import torch
        manifest["torch"] = {
            "version": str(torch.__version__),
            "cuda_available": torch.cuda.is_available(),
            "torch_cuda": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except Exception as exc:  # preflight must survive an absent/broken torch install
        manifest["torch"] = {"error": repr(exc)}

    out = Path(args.write)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
