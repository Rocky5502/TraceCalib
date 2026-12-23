from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate the frozen API portability budget")
    parser.add_argument(
        "--pilot-cells", type=Path, default=Path("artifacts/pilot_results/pilot_cells.csv")
    )
    parser.add_argument(
        "--pricing", type=Path, default=Path("configs/api_pricing_snapshot.yaml")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/api_budget_candidate.json")
    )
    args = parser.parse_args()

    pricing = yaml.safe_load(args.pricing.read_text(encoding="utf-8"))
    cells = pd.read_csv(args.pilot_cells)
    reference = cells[cells["agent_id"].eq(pricing["scope"]["agent"]) & cells["valid"]]
    if reference.empty:
        raise ValueError("No valid pilot cells for the API reference agent")
    mean_input = float(reference["input_tokens"].mean())
    mean_output = float(reference["output_tokens"].mean())
    p95_input = float(reference["input_tokens"].quantile(0.95))
    p95_output = float(reference["output_tokens"].quantile(0.95))
    runs = int(pricing["scope"]["trajectories_per_model"])
    usd_to_cny = float(pricing["usd_to_cny_budget_rate"])

    estimates: list[dict[str, Any]] = []
    expected_cny = 0.0
    p95_envelope_cny = 0.0
    for model_id, spec in pricing["models"].items():
        input_rate = float(spec["input_per_million"])
        output_rate = float(spec["output_per_million"])
        billing_multiplier = float(spec["billing_multiplier"])
        expected_native = (
            mean_input / 1_000_000 * input_rate + mean_output / 1_000_000 * output_rate
        ) * runs * billing_multiplier
        p95_native = (
            p95_input / 1_000_000 * input_rate + p95_output / 1_000_000 * output_rate
        ) * runs * billing_multiplier
        currency = str(spec["currency"])
        expected_model_cny = expected_native * usd_to_cny if currency == "USD" else expected_native
        p95_model_cny = p95_native * usd_to_cny if currency == "USD" else p95_native
        expected_cny += expected_model_cny
        p95_envelope_cny += p95_model_cny
        estimates.append(
            {
                "model_id": model_id,
                "currency": currency,
                "expected_native": round(expected_native, 4),
                "p95_per_run_envelope_native": round(p95_native, 4),
                "expected_cny": round(expected_model_cny, 2),
                "p95_per_run_envelope_cny": round(p95_model_cny, 2),
            }
        )

    contingency = float(pricing["scope"]["contingency_multiplier"])
    payload = {
        "schema_version": 1,
        "status": "BUDGET_CANDIDATE_TASK_IDS_NOT_YET_FROZEN",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_sha(),
        "inputs": {
            "pricing_snapshot": str(args.pricing).replace("\\", "/"),
            "pricing_snapshot_sha256": sha256(args.pricing),
            "pilot_cells": str(args.pilot_cells).replace("\\", "/"),
            "pilot_cells_sha256": sha256(args.pilot_cells),
            "valid_reference_runs": int(len(reference)),
            "mean_input_tokens": mean_input,
            "mean_output_tokens": mean_output,
            "p95_input_tokens": p95_input,
            "p95_output_tokens": p95_output,
        },
        "scope": pricing["scope"],
        "model_estimates": estimates,
        "totals": {
            "expected_cny": round(expected_cny, 2),
            "expected_usd_equivalent": round(expected_cny / usd_to_cny, 2),
            "p95_per_run_envelope_cny": round(p95_envelope_cny, 2),
            "p95_per_run_envelope_usd_equivalent": round(p95_envelope_cny / usd_to_cny, 2),
            "reserved_budget_cny": round(p95_envelope_cny * contingency, 2),
            "reserved_budget_usd_equivalent": round(
                p95_envelope_cny * contingency / usd_to_cny, 2
            ),
        },
        "guards": [
            "The estimate is based on 72 valid local mini-SWE-agent pilot trajectories.",
            (
                "The p95 envelope applies p95 input and output jointly and is deliberately "
                "conservative."
            ),
            "No billable API generation is authorized until the 20 exact task IDs are frozen.",
            "Stop automatically at the reserved CNY ceiling; do not estimate unexecuted cells.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["totals"], indent=2))


if __name__ == "__main__":
    main()
