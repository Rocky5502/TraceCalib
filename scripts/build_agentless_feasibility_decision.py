# ruff: noqa: E501
"""Build the outcome-independent Agentless design decision report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def recommended_option(summary: dict[str, Any]) -> str:
    if summary.get("classification") != "OVER_CONSERVATIVE":
        raise ValueError("Decision report requires a completed screen validation")
    return "B"


def build_report(summary: dict[str, Any]) -> str:
    by_cap = {int(row["requested_cap"]): row for row in summary["cap_sensitivity"]}
    lines = [
        "# Agentless Feasibility Decision",
        "",
        "Status: **DECISION REQUIRED — NO OPTION EXECUTED**",
        "",
        "The retrospective audit classifies the current all-selectable-file screen as "
        "**over-conservative**, not as a faithful estimate of realized runtime coverage. The "
        "comparison below is therefore a bounded design contingency, not authorization to change "
        "the frozen protocol.",
        "",
        "## CPU-only context-cap sensitivity",
        "",
        "All three local deployments use the same 32,768-token serving context. The 32k candidate "
        "therefore has an effective primary-input limit of 29,696 after the frozen safety/output "
        "reservations.",
        "",
        "| Requested cap | Effective limit | Feasible Agentless cells | Fully feasible tasks | Repositories | Fraction | Approximate context-time/KV exposure vs 12k |",
        "|---:|---:|---:|---:|---|---:|---:|",
    ]
    multipliers = {12_000: "1.00×", 16_000: "1.33×", 24_000: "2.00×", 32_000: "up to 2.47×"}
    for cap in (12_000, 16_000, 24_000, 32_000):
        row = by_cap[cap]
        lines.append(
            f"| {cap // 1000}k | {row['effective_primary_input_limit']:,} | "
            f"{row['feasible_agentless_cells']} | {row['fully_feasible_logical_tasks']} | "
            f"{', '.join(row['repositories']) or 'none'} | {row['fraction_of_720']:.1%} | "
            f"{multipliers[cap]} |"
        )
    lines.extend(
        [
            "",
            "The multiplier is a conservative token-processing/KV-cache exposure, not a measured "
            "GPU peak. No higher-cap Gemma/Qwen/Mistral runtime smoke was run, so hardware stability "
            "at these maxima remains unverified.",
            "",
            "## Outcome-independent option comparison",
            "",
            "| Option | Usable cells/tasks | Balance | RQ1/RQ2/RQ3/RQ5 impact | Compute | Bias/comparability risk | Manuscript impact |",
            "|---|---|---|---|---|---|---|",
            "| A — feasibility-matched core | 36 two-agent cells; 2 tasks; 1 repository at 12k | Models/conditions balanced, repository coverage not balanced | RQ1/RQ2 severely underpowered; RQ3 calibration impossible; RQ5 family folds technically present but uninformative | Very low | Extreme feasibility-selection and repository bias | Would require reframing as a tiny feasibility study |",
            "| B — agent-specific coverage | 720 mini-SWE-agent cells; 18 strictly feasible Agentless cells on 2 tasks | Broad mini matrix; Agentless explicitly secondary and imbalanced | RQ1/RQ2 primary inference restricted to mini; RQ3 Agentless policies secondary/limited; RQ5 portability primary on mini with Agentless robustness only | About half of the original core plus the small Agentless subset | High cross-agent comparability risk, but transparent and no cap-induced behavior change | Requires separate estimands and strong coverage limitation language |",
            "| C — global context-cap amendment | At 32k request: 306 matched two-agent cells over 25 fully feasible tasks/5 repositories | Balanced only within the retained matched subset | Improves every RQ relative to A, but changes Agentless deployment and still omits 75 tasks | Potentially up to 2.47× prompt/KV exposure; high-cap hardware smokes required | Context-cap behavior differs from the frozen 12k protocol; retained-task feasibility bias remains | Requires a prospective amendment and separate sensitivity reporting |",
            "| D — prespecified technical exclusion | 18 Agentless valid positions and 702 exclusions, with mini unchanged | Grossly imbalanced | Agent comparisons and Agentless RQ3/RQ5 estimates become non-identifiable or misleading | Low wasted inference | Unacceptable structural missingness and strong selection bias | Dominates threats-to-validity and is not scientifically reasonable |",
            "",
            "## Recommendation",
            "",
            "**Recommend Option B among A–D, provisionally and without execution.** It preserves the "
            "broad mini-SWE-agent study without pretending that 702 structural exclusions form a "
            "balanced comparison, and it avoids changing model behavior through an unvalidated cap "
            "increase. Before adopting B, the preferred engineering follow-up is a separately "
            "approved staged guard: run only the file-level localization prompt, then screen the "
            "actual selected files before any context-bearing localization/repair call. The current "
            "audit does not authorize that protocol change.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = _load(args.summary)
    report = build_report(summary)
    args.out.write_text(report, encoding="utf-8")
    print(json.dumps({"recommended_option": recommended_option(summary)}))


if __name__ == "__main__":
    main()
