"""Guarded runner for frozen RQ3 paired-smoke work orders."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    cells = list(manifest.get("cells") or [])
    execution = [cell for cell in cells if cell.get("execution_required")]
    unsupported = [
        cell
        for cell in cells
        if cell.get("agent_id") == "agentless" and cell.get("action") == "replan"
    ]
    launchable = bool(execution) and all(cell.get("launchable") is True for cell in execution)
    if any(cell.get("launchable") for cell in unsupported):
        raise ValueError("Agentless replan must remain unsupported")
    return {
        "status": "READY" if launchable else "BLOCKED",
        "cell_count": len(cells),
        "execution_required": len(execution),
        "launchable": sum(cell.get("launchable") is True for cell in execution),
        "agentless_replan_unsupported": len(unsupported) == 1,
    }


def run(manifest: dict[str, Any], handler: Path) -> list[dict[str, Any]]:
    audit = validate_manifest(manifest)
    if audit["status"] != "READY":
        raise ValueError("paired-smoke manifest is not launchable")
    results = []
    for cell in manifest["cells"]:
        if not cell.get("execution_required"):
            continue
        completed = subprocess.run(
            [str(handler), json.dumps(cell, separators=(",", ":"))],
            check=True,
            capture_output=True,
            text=True,
            timeout=1_200,
        )
        result = json.loads(completed.stdout)
        required = {
            "status",
            "trace_schema_valid",
            "trace_reconstructable",
            "resource_accounting_valid",
        }
        if required.difference(result):
            raise ValueError("paired-smoke handler result is incomplete")
        results.append({"smoke_id": cell["smoke_id"], **result})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--handler", type=Path)
    args = parser.parse_args()
    manifest = _load(args.manifest)
    audit = validate_manifest(manifest)
    if args.execute:
        if args.handler is None:
            raise ValueError("--handler is required with --execute")
        audit["results"] = run(manifest, args.handler)
    args.audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
