"""Build deterministic random matched-budget assignments from frozen thresholds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build(paired: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    if thresholds.get("status") != "FROZEN":
        raise ValueError("thresholds must be frozen")
    matched = thresholds["random_matched_budget"]
    rate = float(matched["intervention_rate"])
    seed = int(matched["random_seed"])
    cells = []
    for cell in paired.get("cells") or []:
        key = f"{seed}:{cell['source_run_id']}"
        draw = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) / float(16**16)
        cells.append({**cell, "matched_budget_draw": draw, "intervene": draw < rate})
    return {
        "schema_version": 1,
        "status": "FROZEN",
        "sealed_test_outcomes_opened": False,
        "intervention_rate": rate,
        "random_seed": seed,
        "cells": cells,
        "selected": sum(bool(cell["intervene"]) for cell in cells),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = build(_load(args.paired), _load(args.thresholds))
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "selected": payload["selected"]}))


if __name__ == "__main__":
    main()
