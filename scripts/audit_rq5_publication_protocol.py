#!/usr/bin/env python3
"""Audit publication-facing RQ5 identity against the frozen canonical derivative."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

AMENDMENT_SHA = "d5d202e6ae3f1725ce908a976a7246897fd215d1b52ff180774764e4fb72e096"
CANONICAL_PROTOCOL = Path(
    "artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.smoke-passed.v1.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(repo: Path, overleaf: Path, report: Path) -> dict:
    protocol = json.loads((repo / CANONICAL_PROTOCOL).read_text(encoding="utf-8"))
    amendment = repo / "artifacts/protocol_amendments/rq5-api-deepseek-canonical-endpoint.v1.json"
    compatibility = json.loads(
        (repo / "artifacts/analysis/rq5_api/deepseek_canonical_compatibility_audit.json").read_text(
            encoding="utf-8"
        )
    )
    models = yaml.safe_load((repo / "configs/models.yaml").read_text(encoding="utf-8"))
    api = yaml.safe_load(
        (repo / "configs/experiments/api_portability.yaml").read_text(encoding="utf-8")
    )
    cells = protocol["cells"]
    family_counts = Counter(row["family"] for row in cells)
    agent_counts = Counter(row["agent"] for row in cells)
    condition_counts = Counter(row["condition"] for row in cells)
    access_dates = {
        row["api_access_timestamp"][:10]
        for row in compatibility["calls"]
        if row["provider"].endswith("/deepseek")
    }
    publication_text = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(overleaf.rglob("*.tex"))
    )
    figure_source = (overleaf / "scripts/generate_camera_ready_figures.py").read_text(
        encoding="utf-8"
    )
    checks = {
        "amendment_sha": sha256(amendment) == AMENDMENT_SHA,
        "total_cells_912": protocol["total_cells"] == len(cells) == 912,
        "four_provider_families": set(family_counts)
        == {"openai", "anthropic", "deepseek", "google"},
        "two_agents": set(agent_counts) == {"mini_swe_agent", "agentless"},
        "three_frozen_conditions": set(condition_counts)
        == {"clean", "ambiguous_specification", "retrieval_degradation"},
        "canonical_endpoint": protocol["models"]["deepseek"] == "deepseek-flash",
        "documented_identity": protocol["provider_specific_amendments"]["deepseek"]
        ["documented_served_model"]
        == "DeepSeek-V4.1-Flash",
        "compatibility_pass": compatibility["status"] == "PASS",
        "access_date_from_ledger": access_dates == {"2026-09-20"},
        "main_unauthorized": protocol["main_execution_authorized"] is False,
        "test_sealed": protocol["test_partition_accessed_during_amendment"] is False,
        "secondary_not_leaderboard": api["execution_gates"]["provider_ranking_is_objective"]
        is False,
        "current_model_config": models["api_reference_models"]["deepseek"]["model_id"]
        == "deepseek-flash",
        "current_api_config": api["models"]["deepseek"] == "deepseek-flash",
        "table4_canonical": (
            "DeepSeek-V4.1-Flash & API robustness" in publication_text
            and "\\texttt{deepseek-flash}; accessed 2026-09-20" in publication_text
        ),
        "results_rows_canonical": "DeepSeek V4 Flash & API" not in publication_text,
        "figure_source_canonical": (
            '"DeepSeek-V4.1-Flash"' in figure_source
            and '"DeepSeek V4 Flash"' not in figure_source
        ),
        "historical_alias_not_erased": (
            "deepseek-v4-flash"
            in (repo / "artifacts/analysis/rq5_api/api_cost_ledger.csv").read_text(
                encoding="utf-8"
            )
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    lines = [
        "# RQ5 publication/protocol consistency audit",
        "",
        f"**Status: {status}.** This audit is non-executing and does not open TEST.",
        "",
        "| Contract | Verified value |",
        "|---|---|",
        f"| Frozen cells | {len(cells)} |",
        f"| Provider families | {', '.join(sorted(family_counts))} |",
        f"| Agents | {', '.join(sorted(agent_counts))} |",
        f"| Conditions | {', '.join(sorted(condition_counts))} |",
        "| DeepSeek requested endpoint | `deepseek-flash` |",
        "| Documented served identity | DeepSeek-V4.1-Flash |",
        "| Compatibility access date | 2026-09-20 (from call ledger) |",
        "| Amendment | `rq5-api-deepseek-canonical-endpoint-v1` |",
        f"| Amendment SHA-256 | `{AMENDMENT_SHA}` |",
        "| Role | Secondary portability stress test; not a provider leaderboard |",
        "| MAIN / TEST | Unauthorized / sealed |",
        "",
        "## Checks",
        "",
        *[f"- {'PASS' if passed else 'FAIL'} — `{name}`" for name, passed in checks.items()],
        "",
        "Historical `deepseek-v4-flash` request/response rows, smoke reports, and parent protocol "
        "artifacts remain unchanged. Current configs and publication tables point to the "
        "prospective canonical derivative; no performance claim is made from the compatibility "
        "smoke.",
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"status": status, "checks": checks, "report": report.as_posix()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--overleaf", type=Path, required=True)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/RQ5_PUBLICATION_PROTOCOL_CONSISTENCY_AUDIT.md")
    )
    args = parser.parse_args()
    result = audit(args.repo.resolve(), args.overleaf.resolve(), args.report)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
