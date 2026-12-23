"""Analyze frozen RQ3 Pro V2 outcomes using accepted receipts, without new runs."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from scripts.audit_rq3_v2_midpoint_progress import (
    AUDITS,
    BUDGETS,
    FROZEN,
    PRIVATE,
    RECONCILED,
    TERMINAL,
    attempt,
    audit,
    read,
    sha,
)
from tracecalib.evaluation.rq3 import success_cost_frontier
from tracecalib.evaluation.rq3_paired import CONTROLS, STAGE
from tracecalib.evaluation.statistics import _repository_sign_flip_p_value, holm_adjust
from tracecalib.instrumentation.uncertainty import request_log_usage

COHORT = Path("artifacts/protocol_amendments/rq3-pro-v2-cohort-v1.json")
NATIVE = AUDITS / "rq3_v2_native_roster_accounting.json"
MIDPOINT = AUDITS / "rq3_v2_midpoint_roster_through_29_accepted_terminal.json"
HOLD_28 = AUDITS / "rq3_v2_roster28_midpoint_census_hold.json"
CAL = Path("artifacts/frozen/rq3_policy_calibration.966.resource-amended.json")
DIMENSIONS = ("input_tokens", "output_tokens", "tests", "wall_seconds", "provider_cost_usd")
SEED = 20261004
RESAMPLES = 2000


@dataclass(frozen=True)
class Arm:
    resolved: bool
    strict: bool
    usage: dict[str, float | None]

    def cost(self, weights: dict[str, float]) -> float | None:
        if any(value is None for value in self.usage.values()):
            return None
        return sum(self.usage[key] * weights[key] for key in DIMENSIONS)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def resource_vector(usage: dict) -> dict[str, float | None]:
    values = {key: usage[key] for key in DIMENSIONS}
    for key, value in values.items():
        if value is None:
            continue
        require(
            type(value) in (float, int) and math.isfinite(value) and value >= 0,
            f"Invalid measured resource {key}",
        )
        if key in DIMENSIONS[:3]:
            require(type(value) is int, f"Expected a counted resource for {key}")
    return values


def terminal_panels(order, policies):
    roots = (PRIVATE / "terminal_batch_v2", *sorted(PRIVATE.glob("accepted_terminal_batch_*")))
    terminal = read(TERMINAL)
    require(terminal["native_roster_accounting_sha256"] == sha(NATIVE), "Native census changed")
    batch_index = {}
    for root in roots:
        manifest = root / "freeze.json"
        batch = read(root / "acceptance.json")
        for panel in batch["panels"]:
            digest = panel["cells_sha256"]
            require(digest not in batch_index, "Duplicate terminal panel receipts")
            batch_index[digest] = (root, manifest, batch["manifest_sha256"], panel["instance_id"])
    results = {}
    for evidence in terminal["panels"]:
        pos = evidence["roster_position"]
        instance = order[pos - 1]
        if pos == 1:
            folder = attempt(instance)
            cells = folder / "terminal_recovered_arms/completed_panel.json"
            receipt = folder / "terminal_recovery_acceptance.json"
            manifest = folder / "terminal_recovery_freeze.json"
            binding = read(receipt)["manifest_sha256"]
        else:
            root, manifest, binding, candidate = batch_index[evidence["cells_sha256"]]
            require(candidate == instance, f"Incorrect terminal instance at {pos}")
            folder = attempt(instance).parents[1] / root.name / instance
            cells, receipt = folder / "cells.json", folder / "acceptance.json"
        require(
            sha(cells) == evidence["cells_sha256"]
            and sha(receipt) == evidence["panel_acceptance_sha256"]
            and sha(manifest) == evidence["frozen_batch_manifest_sha256"] == binding,
            f"Terminal panel hash mismatch at {pos}",
        )
        rows = read(cells)["rows"]
        arms = {
            (row["policy_name"], row["budget"]): Arm(
                row["resolved"],
                True if pos == 1 else row["strict_census_eligible"],
                resource_vector(row["usage"]),
            )
            for row in rows
        }
        require(
            pos not in results
            and len(rows) == len(arms) == evidence["scored_cells"]
            and set(arms) == {(policy, budget) for policy in policies for budget in BUDGETS}
            and all(type(arm.resolved) is type(arm.strict) is bool for arm in arms.values())
            and sum(arm.strict for arm in arms.values()) == evidence["strict_census_cells"]
            and sum(arm.resolved for arm in arms.values()) == evidence["resolved"]
            and len({row["checkpoint_sha256"] for row in rows}) == 1,
            f"Terminal panel case census, outcome, or checkpoint mismatch at {pos}",
        )
        results[pos] = arms
    require(
        set(results).isdisjoint(terminal["unscored_roster_positions"])
        and sum(len(arms) for arms in results.values()) == terminal["accepted_terminal_slots"],
        "Terminal inclusion differs from accounting",
    )
    return results


def strict_grade(grade: dict) -> bool:
    return grade.get("strict_census_eligible") is not False and (
        grade["parsed_tests"] == grade["required_tests"] > 0
    )


def suffix_vector(log, receipt):
    require(
        log["requests"] == receipt.get("native_calls", receipt.get("completed_native_calls")),
        "Midpoint native suffix request count differs from the receipt",
    )
    return resource_vector({
        "input_tokens": log["primary_input_tokens"],
        "output_tokens": log["primary_output_tokens"],
        "tests": receipt["public_test_commands"],
        "wall_seconds": receipt["wall_seconds"],
        "provider_cost_usd": 0.0,  # The pinned local server has no provider billing.
    })


def midpoint_panels(order):
    census = audit()
    stored = read(MIDPOINT)
    require(
        all(stored[key] == value for key, value in census.items())
        and census["held_eligible_positions"] == [28]
        and census["pending_eligible_positions"] == [],
        "Frozen midpoint census differs from the verified archive",
    )
    held = attempt(order[27])
    evidence_28 = read(HOLD_28)
    require(
        sha(held / "mid_finish/acceptance.json") == evidence_28["attempt_sha256"]
        and sha(held / "mid_control/acceptance.json") == evidence_28["accepted_control_sha256"]
        and sha(held / "mid_finish_freeze.json") == evidence_28["manifest_sha256"],
        "Position 28 midpoint hold receipts have changed",
    )
    totals, actions, receipts = {}, {}, {}
    for panel in census["panels"]:
        pos = panel["roster_position"]
        folder = attempt(order[pos - 1])
        finish = folder / "mid_finish"
        outcome = AUDITS / RECONCILED[pos][0] if pos in RECONCILED else finish / "acceptance.json"
        published = AUDITS / f"rq3_v2_roster{pos:02}_midpoint_panel.json" if pos >= 25 else outcome
        require(sha(published) == panel["receipt_sha256"], f"Midpoint receipt changed at {pos}")
        control_dir = folder / "mid_control"
        control_receipt = control_dir / "acceptance.json"
        control = read(control_receipt)
        if "server_usage" not in control:
            original_control = control_receipt
            control_receipt = control_dir / "acceptance.reconciled.json"
            control = read(control_receipt)
            require(
                control["original_unscored_receipt_sha256"] == sha(original_control),
                f"Unbound midpoint control recovery at {pos}",
            )
        control_grade_path = control_dir / "offline_grade.json"
        control_grade = read(control_grade_path)
        control_usage = suffix_vector(control["server_usage"], control["suffix_receipt"])
        manifest = folder / "mid_finish_freeze.json"
        action_path = folder / "mid_actions_acceptance.json"
        actions_receipt = read(action_path)
        if "branches" not in actions_receipt:
            original_action = action_path
            action_path = folder / "mid_actions_acceptance.reconciled.json"
            actions_receipt = read(action_path)
            recovery = AUDITS / f"rq3_v2_roster{pos:02}_midpoint_action_path_recovery.json"
            require(
                actions_receipt["original_action_attempt_sha256"] == sha(original_action)
                and sha(action_path) == read(recovery)["private_recovery_sha256"]
                and sha(recovery)
                == read(AUDITS / f"rq3_v2_roster{pos:02}_midpoint_panel.json")[
                    "actions_recovery_sha256"
                ],
                f"Unbound midpoint action recovery at {pos}",
            )
        action_rows = {
            branch["budget_completion_tokens"]: branch for branch in actions_receipt["branches"]
        }
        result = read(outcome)
        require(result["manifest_sha256"] == sha(manifest), f"Midpoint freeze changed at {pos}")
        totals[pos], actions[pos] = {}, {}
        bindings = [outcome, manifest, control_receipt, control_grade_path, action_path]
        checkpoint = sha(folder / "half_checkpoint.json")
        for row in result["rows"]:
            budget = row["budget_completion_tokens"]
            grade = control_grade
            if budget:
                branch = action_rows[budget]
                require(
                    all(
                        row[key] == branch[key]
                        for key in ("checkpoint_sha256", "usage", "model_calls")
                    )
                    and row["checkpoint_sha256"] == checkpoint,
                    f"Midpoint action receipt differs for {pos}/{budget}",
                )
                action = resource_vector(row["usage"])
            else:
                action = dict.fromkeys(DIMENSIONS, 0)
            native = control_usage
            if not row["control_reused"]:
                branch = finish / str(budget)
                suffix_path = branch / "native_suffix.json"
                log_path = branch / "suffix_requests.jsonl"
                suffix = read(suffix_path)
                log = request_log_usage(log_path)
                require(
                    row.get("native_suffix", suffix) == suffix
                    and row.get("native_suffix_sha256", sha(suffix_path)) == sha(suffix_path)
                    and row["native_usage"] == log,
                    f"Midpoint suffix evidence differs for {pos}/{budget}",
                )
                native = suffix_vector(log, suffix)
                bindings.extend((suffix_path, log_path))
                if row.get("strict_census_eligible") is not False:
                    grade_path = branch / "offline_grade.json"
                    grade = read(grade_path)
                    require(
                        suffix["candidate_sha256"] == grade["candidate_sha256"],
                        f"Midpoint patched grade differs at {pos}/{budget}",
                    )
                    bindings.append(grade_path)
            strict = row.get("strict_census_eligible", strict_grade(grade))
            resolved = row["resolved"]
            require(
                type(strict) is type(resolved) is bool
                and resolved == panel["resolved_by_budget"][str(budget)]
                and (not strict or (strict_grade(grade) and resolved == grade["resolved"])),
                f"Midpoint outcome or strict census differs at {pos}/{budget}",
            )
            combined = {
                key: None if None in (native[key], action[key]) else native[key] + action[key]
                for key in DIMENSIONS
            }
            totals[pos][budget] = Arm(resolved, strict, combined)
            actions[pos][budget] = Arm(resolved, strict, action)
        receipts[str(pos)] = sorted({sha(path) for path in bindings})
    return totals, actions, receipts


def conditional_effect(values, repositories):
    grouped = {}
    for position, value in values.items():
        grouped.setdefault(repositories[position], []).append(value)
    rng = np.random.default_rng(SEED)
    samples = np.array([
        rng.choice(group, size=(RESAMPLES, len(group)), replace=True).mean(axis=1)
        for group in grouped.values()
    ])
    return {
        "task_weighted": mean(values.values()),
        "ci95": np.quantile(
            np.average(samples, axis=0, weights=list(map(len, grouped.values()))), [0.025, 0.975]
        ).tolist(),
        "equal_repository": mean(map(mean, grouped.values())),
        "equal_repository_ci95": np.quantile(samples.mean(axis=0), [0.025, 0.975]).tolist(),
        "by_repository": {
            repo: {"pairs": len(group), "mean": mean(group)} for repo, group in grouped.items()
        },
    }


def compare(panels, reference, comparator, repositories, weights, *, strict, tolerance=None):
    pairs = {
        pos: (arms[reference], arms[comparator])
        for pos, arms in panels.items()
        if not strict or (arms[reference].strict and arms[comparator].strict)
    }
    differences = {pos: int(a.resolved) - int(b.resolved) for pos, (a, b) in pairs.items()}
    costs = {pos: (a.cost(weights), b.cost(weights)) for pos, (a, b) in pairs.items()}
    costs = {pos: (a, b) for pos, (a, b) in costs.items() if a is not None and b is not None}
    means = [mean(column) for column in zip(*costs.values(), strict=True)]
    require(len(means) == 2, "No complete paired costs")
    left, right = means
    matched = None if tolerance is None else abs(left - right) <= tolerance * left
    relative_gap = abs(left - right) / left if left else (None if right else 0.0)
    cost_differences = {pos: a - b for pos, (a, b) in costs.items()}
    # Cost-incomplete pairs remain in outcome summaries. Only pairs used to pass the
    # cost gate enter the matched-effect test.
    sign_flips = None
    if matched:
        scores = pd.DataFrame([
            {"repository": repositories[pos], "difference": differences[pos]} for pos in costs
        ])
        p_value, assignments = _repository_sign_flip_p_value(
            scores, repository="repository", permutations=8, seed=SEED
        )
        require(assignments == 8, "Frozen comparison requires exactly three repositories")
        sign_flips = {"p": p_value, "assignments": assignments}
    return {
        "outcome_pairs": len(pairs),
        "cost_pairs": len(costs),
        "outcome_pair_positions": list(pairs),
        "cost_pair_positions": list(costs),
        "reference_resolved": sum(a.resolved for a, _ in pairs.values()),
        "comparator_resolved": sum(b.resolved for _, b in pairs.values()),
        "reference_mean_cost": left,
        "comparator_mean_cost": right,
        "relative_absolute_cost_gap": relative_gap,
        "budget_matched": matched,
        "success_difference": conditional_effect(differences, repositories),
        "cost_delta": conditional_effect(cost_differences, repositories),
        "reference_mean_components": {
            key: mean(pairs[pos][0].usage[key] for pos in costs) for key in DIMENSIONS
        },
        "comparator_mean_components": {
            key: mean(pairs[pos][1].usage[key] for pos in costs) for key in DIMENSIONS
        },
        "repository_sign_flip": sign_flips,
    }


def summaries(panels, weights, *, strict):
    """Use common complete blocks for comparisons across all policies and caps."""
    eligible = {
        pos: arms for pos, arms in panels.items()
        if all(
            arm.cost(weights) is not None and (arm.strict or not strict) for arm in arms.values()
        )
    }
    require(bool(eligible), "No common complete resource blocks")
    rows = []
    for policy, budget in sorted(next(iter(eligible.values()))):
        arms = [block[policy, budget] for block in eligible.values()]
        rows.append({
            "policy_id": f"{policy}:{budget}",
            "policy_name": policy,
            "completion_token_cap": budget,
            "cost_vector": "frozen_train_cal",
            "tasks": len(arms),
            "resolved": sum(arm.resolved for arm in arms),
            "resolved_rate": mean(int(arm.resolved) for arm in arms),
            "mean_scalar_added_cost": mean(arm.cost(weights) for arm in arms),
            "mean_components": {key: mean(arm.usage[key] for arm in arms) for key in DIMENSIONS},
        })
    per_policy = {}
    frame = pd.DataFrame(rows)
    frontier, area = success_cost_frontier(frame)
    for policy, group in frame.groupby("policy_name"):
        _, policy_area = success_cost_frontier(group)
        per_policy[str(policy)] = policy_area.to_dict("records")[0]
    return {
        "tasks": len(eligible),
        "policy_budget": rows,
        "observed_frontier": frontier[[
            "policy_id", "mean_scalar_added_cost", "frontier_success_rate", "is_pareto",
        ]].to_dict("records"),
        "normalized_area": area.to_dict("records")[0],
        "per_policy_normalized_area": per_policy,
    }


def analyze():
    frozen, cohort, cal = read(FROZEN), read(COHORT), read(CAL)
    require(
        sha(COHORT) == frozen["input_sha256"][COHORT.as_posix()]
        and sha(CAL) == frozen["input_sha256"][CAL.as_posix()]
        and tuple(cohort["proposed_budget_grid"]["additional_completion_tokens"]) == BUDGETS,
        "Frozen cohort, budget grid, or cost vector changed",
    )
    tolerance = cal["matched_budget_relative_tolerance"]
    require(
        tolerance == cohort["proposed_budget_grid"]["matched_budget_relative_tolerance"]
        and tuple(cal["resource_contract"]["primary_dimensions"]) == DIMENSIONS
        and not cal["sealed_test_outcomes_used"],
        "Frozen matched-cost dimensions or gate changed",
    )
    order = frozen["task_order"]
    repo_by_task = {row["instance_id"]: row["repo"] for row in cohort["tasks"]}
    repositories = {pos: repo_by_task[task] for pos, task in enumerate(order, 1)}
    weights = cal["resource_contract"]["weights"]
    policies = [row["name"] for row in cohort["proposed_policies"] if row["name"] != "fixed_retry"]
    terminal = terminal_panels(order, policies)
    midpoint, midpoint_actions, midpoint_receipts = midpoint_panels(order)
    native = read(NATIVE)
    analysis = {
        "status": "COMPLETE",
        "input_sha256": {
            p.as_posix(): sha(p) for p in (COHORT, FROZEN, CAL, NATIVE, TERMINAL, MIDPOINT, HOLD_28)
        },
        "bootstrap": {"draws": RESAMPLES, "seed": SEED, "strata": "observed repositories"},
        "resource_contract": cal["resource_contract"],
        "relative_tolerance": tolerance,
        "native_baselines": {
            "scored": native["accepted_baselines"],
            "strict": native["strict_census_baselines"],
            "resolved": native["accepted_baselines_resolved"],
            "unscored_positions": native["unscored_roster_positions"],
        },
        "terminal_cost_scope": "Incremental post-terminal action costs, excluding native baseline.",
        "midpoint_cost_scope": (
            "Native suffix plus incremental actions; common prefix and offline grading excluded."
        ),
        "midpoint_resource_receipt_sha256_by_position": midpoint_receipts,
        "held_midpoint_position": 28,
        "terminal_incomplete_cost_cells": [
            {"position": pos, "policy": policy, "cap": cap, "measured_components": arm.usage}
            for pos, arms in terminal.items() for (policy, cap), arm in arms.items()
            if arm.cost(weights) is None
        ],
    }
    for strict, scope in [(False, "accepted"), (True, "strict_census")]:
        primary = []
        for cap in BUDGETS[1:]:
            for control in CONTROLS:
                result = compare(
                    terminal, (STAGE, cap), (control, cap), repositories, weights,
                    strict=strict, tolerance=tolerance,
                )
                primary.append({"completion_token_cap": cap, "control": control, **result})
        raw = [row["repository_sign_flip"] for row in primary]
        for row, adjusted in zip(
            primary, holm_adjust(r["p"] if r is not None else 1.0 for r in raw), strict=True,
        ):
            row["holm_p"] = float(adjusted) if row["repository_sign_flip"] is not None else None
        middle = [
            {
                "treatment_completion_token_cap": cap,
                **compare(midpoint, cap, 0, repositories, weights, strict=strict),
                "incremental_action_only": compare(
                    midpoint_actions, cap, 0, repositories, weights, strict=strict
                ),
            }
            for cap in BUDGETS[1:]
        ]
        analysis[scope] = {
            "terminal_outcomes_by_cap": {
                cap: {
                    "scored": sum(
                        not strict or arm.strict for arms in terminal.values()
                        for (_, budget), arm in arms.items() if cap == budget
                    ),
                    "resolved": sum(
                        arm.resolved and (not strict or arm.strict) for arms in terminal.values()
                        for (_, budget), arm in arms.items() if cap == budget
                    ),
                }
                for cap in BUDGETS
            },
            "terminal_primary": primary,
            "terminal_frontier": summaries(terminal, weights, strict=strict),
            "midpoint_by_cap": {
                cap: {
                    "scored": sum(not strict or arms[cap].strict for arms in midpoint.values()),
                    "resolved": sum(
                        arms[cap].resolved and (not strict or arms[cap].strict)
                        for arms in midpoint.values()
                    ),
                }
                for cap in BUDGETS
            },
            "midpoint_pairs": middle,
        }
    return analysis


def render_tex(analysis):
    labels = {
        "random_matched_budget": "Random matched-budget",
        "matched_more_compute": "More compute",
    }
    accepted = analysis["accepted"]
    strict = analysis["strict_census"]
    terminal_rows = accepted["terminal_outcomes_by_cap"].values()
    terminal = sum(row["scored"] for row in terminal_rows)
    strict_terminal = sum(row["scored"] for row in strict["terminal_outcomes_by_cap"].values())
    mid = sum(row["scored"] for row in accepted["midpoint_by_cap"].values())
    strict_mid = sum(row["scored"] for row in strict["midpoint_by_cap"].values())
    terminal_resolved = sum(row["resolved"] for row in terminal_rows)
    mid_resolved = sum(row["resolved"] for row in accepted["midpoint_by_cap"].values())
    accepted_frontier = accepted["terminal_frontier"]
    strict_frontier = strict["terminal_frontier"]
    a_area = accepted_frontier["normalized_area"]["success_cost_area"]
    s_area = strict_frontier["normalized_area"]["success_cost_area"]
    matched = sum(row["budget_matched"] for row in accepted["terminal_primary"])
    strict_matched = sum(row["budget_matched"] for row in strict["terminal_primary"])
    family = len(accepted["terminal_primary"])
    tolerance = analysis["relative_tolerance"]
    missing = len(analysis["terminal_incomplete_cost_cells"])
    lines = [
        "% Generated by scripts/analyze_rq3_v2_matched_budget.py.",
        r"\paragraph{Matched-budget and resource results.}",
        f"The terminal policies resolved {terminal_resolved} of {terminal} scored slots,",
        f"and fixed retry resolved {mid_resolved} of {mid} scored midpoint arms.",
        f"Strict census retained {strict_terminal} terminal slots and {strict_mid} midpoint arms.",
        f"Each strict midpoint comparison retained {strict['midpoint_pairs'][0]['outcome_pairs']}"
        " task pairs.",
        r"Table~\ref{tab:rq3-v2-cost} shows the costs at the frozen completion-token caps.",
        rf"{matched} of {family} primary comparisons met the {tolerance * 100:.0f}\%"
        f" realized-cost tolerance ({strict_matched} of {family} under strict census).",
        "Success differences are descriptive wherever the realized-cost gate fails.",
        f"The normalized success--cost area was {a_area:.2f} across",
        f"{accepted_frontier['tasks']} complete common task blocks",
        f"and {s_area:.2f} across {strict_frontier['tasks']} strict common blocks.",
        f"The {missing} terminal slot with missing command wall time contributed to the",
        "outcome tally. Its task block was excluded from the complete-cost frontier.",
        "The zero-resolution floor prevents an inference of comparable effectiveness.",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{RQ3 extension. Mean normalized costs on complete task pairs at frozen",
        r"completion-token caps.}",
        r"\label{tab:rq3-v2-cost}",
        r"\small",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}",
        r"\toprule",
        r"Comparison & Cap & Pairs & Control & Treatment & $\Delta$ [95\% interval] \\",
        r"\midrule",
    ]
    for scope, group in [("Accepted outcomes", accepted), ("Strict-census sensitivity", strict)]:
        if group is strict:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{6}{@{}l}{\emph{" + scope + r"}} \\")
        pairs = [
            (labels[row["control"]], row["completion_token_cap"], row)
            for row in group["terminal_primary"]
        ] + [
            ("Fixed retry (midpoint)", row["treatment_completion_token_cap"], row)
            for row in group["midpoint_pairs"]
        ]
        for label, cap, row in pairs:
            effect = row["cost_delta"]
            low, high = effect["ci95"]
            lines.append(
                f"{label} & {cap:,} & {row['cost_pairs']} & "
                f"{row['comparator_mean_cost']:.3f} & {row['reference_mean_cost']:.3f} & "
                rf"$ {effect['task_weighted']:.3f}\ [{low:.3f},\,{high:.3f}]$ \\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}\par\smallskip",
        r"\parbox{\linewidth}{\small\raggedright Cap is the added completion-token allowance.",
        r"$\Delta$ is treatment minus control. Intervals resample paired tasks within each",
        r"observed repository. Terminal costs count post-checkpoint actions and use the",
        r"stage-aware policy as treatment. Midpoint costs include the native suffix and compare",
        r"fixed retry with a zero-added-budget continuation from the same snapshot.",
        r"Provider charges were zero for local calls. CPU and GPU time were unavailable.}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tex", type=Path)
    args = parser.parse_args()
    result = analyze()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    if args.tex:
        args.tex.write_text(render_tex(result), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
