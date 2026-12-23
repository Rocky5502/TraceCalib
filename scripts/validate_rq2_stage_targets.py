"""Validate blinded, human-locked RQ2 failure-stage target JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracecalib.analysis.rq2_targets import validate_locked_targets


def packet_ids_from_manifest(manifest: dict[str, object]) -> set[str]:
    """Return packet IDs from either supported manifest layout."""
    rows = manifest.get("packets")
    if rows is None:
        rows = manifest.get("records")
    if not isinstance(rows, list):
        raise ValueError("packet manifest must contain a 'packets' or 'records' list")
    return {str(row["packet_id"]) for row in rows if isinstance(row, dict)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument(
        "--packet-manifest",
        type=Path,
        help="Optional JSON manifest whose packets define the allowed packet IDs.",
    )
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.labels.read_text(encoding="utf-8").splitlines()]
    allowed: set[str] | None = None
    if args.packet_manifest:
        manifest = json.loads(args.packet_manifest.read_text(encoding="utf-8"))
        allowed = packet_ids_from_manifest(manifest)
    validated = validate_locked_targets(rows, allowed_packet_ids=allowed)
    print(json.dumps({"status": "PASS", "locked_targets": len(validated)}))


if __name__ == "__main__":
    main()
