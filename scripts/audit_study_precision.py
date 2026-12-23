from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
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


def auc_standard_error(auc: float, positives: int, negatives: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    variance = (
        auc * (1 - auc)
        + (positives - 1) * (q1 - auc * auc)
        + (negatives - 1) * (q2 - auc * auc)
    ) / (positives * negatives)
    return math.sqrt(max(variance, 0))


def two_sided_power(delta: float, standard_error: float, alpha: float = 0.05) -> float:
    normal = statistics.NormalDist()
    critical = normal.inv_cdf(1 - alpha / 2)
    standardized = delta / standard_error
    return normal.cdf(-critical - standardized) + 1 - normal.cdf(critical - standardized)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit full-study precision before task freezing")
    parser.add_argument(
        "--tasks", type=Path, default=Path("artifacts/study_task_manifest.candidate.json")
    )
    parser.add_argument(
        "--pilot-summary", type=Path, default=Path("artifacts/pilot_results/pilot_summary.json")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/design_precision.yaml")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/study_precision_audit.json")
    )
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    pilot = json.loads(args.pilot_summary.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    task_rows = pd.DataFrame(tasks["tasks"])
    test_rows = task_rows[task_rows["partition"].eq("test")]
    pairs = int(config["agent_model_pairs"])
    test_condition_counts = {
        condition: sum(
            instance_id in set(test_rows["instance_id"])
            for instance_id in instance_ids
        )
        for condition, instance_ids in tasks["condition_subsets"].items()
    }
    total_test_runs = (
        len(test_rows) * pairs
        + test_condition_counts["ambiguous_specification"] * pairs
        + test_condition_counts["retrieval_degradation"] * pairs
        + test_condition_counts["repeated_seeds"]
        * pairs
        * int(config["additional_seeds"])
    )
    mean_runs_per_task = total_test_runs / len(test_rows)
    design_effect = 1 + (mean_runs_per_task - 1) * float(
        config["task_intraclass_correlation"]
    )
    effective_n = total_test_runs / design_effect
    auc = float(config["planning_auc"])
    rows: list[dict[str, Any]] = []
    for prevalence in config["failure_prevalence_scenarios"]:
        positives = max(2, round(total_test_runs * float(prevalence)))
        negatives = max(2, total_test_runs - positives)
        naive_se = auc_standard_error(auc, positives, negatives)
        cluster_se = naive_se * math.sqrt(design_effect)
        paired_se = cluster_se * math.sqrt(
            2 * (1 - float(config["paired_score_correlation"]))
        )
        rows.append(
            {
                "failure_prevalence": float(prevalence),
                "positive_runs": positives,
                "negative_runs": negatives,
                "auc": auc,
                "naive_auc_ci_half_width": 1.96 * naive_se,
                "cluster_adjusted_auc_ci_half_width": 1.96 * cluster_se,
                "approximate_power_for_auc_difference": two_sided_power(
                    float(config["planning_auc_difference"]), paired_se
                ),
            }
        )
    worst_auc_half_width = max(row["cluster_adjusted_auc_ci_half_width"] for row in rows)
    brier_half_width = 1.96 * math.sqrt(0.25 / effective_n)
    adequacy = config["adequacy"]
    checks = {
        "test_tasks": len(test_rows) >= int(adequacy["minimum_test_tasks"]),
        "test_repositories": test_rows["repo"].nunique()
        >= int(adequacy["minimum_test_repositories"]),
        "auc_precision": worst_auc_half_width
        <= float(adequacy["maximum_cluster_adjusted_auc_ci_half_width"]),
        "brier_precision": brier_half_width
        <= float(adequacy["maximum_cluster_adjusted_brier_ci_half_width"]),
    }
    passed = all(checks.values())
    pilot_matrix = pilot["primary_matrix"]
    payload = {
        "schema_version": 1,
        "status": "ADEQUATE_WITH_LIMITATIONS" if passed else "INADEQUATE_REDESIGN_REQUIRED",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_sha(),
        "inputs": {
            "task_manifest_sha256": sha256(args.tasks),
            "pilot_summary_sha256": sha256(args.pilot_summary),
            "config_sha256": sha256(args.config),
        },
        "design": {
            "test_tasks": int(len(test_rows)),
            "test_repositories": int(test_rows["repo"].nunique()),
            "planned_test_runs": int(total_test_runs),
            "mean_runs_per_task": mean_runs_per_task,
            "planning_task_icc": float(config["task_intraclass_correlation"]),
            "design_effect": design_effect,
            "effective_run_count": effective_n,
            "pilot_failure_prevalence": pilot_matrix["unresolved_valid_cells"]
            / pilot_matrix["valid_cells"],
        },
        "precision_scenarios": rows,
        "cluster_adjusted_worst_auc_ci_half_width": worst_auc_half_width,
        "cluster_adjusted_brier_ci_half_width_upper_bound": brier_half_width,
        "checks": checks,
        "limitations": [
            "Only four repositories are sealed-test clusters; repository bootstrap is coarse.",
            "High failure prevalence limits AUROC precision through a small resolved class.",
            "Power estimates depend on assumed ICC, score correlation, and effect size.",
            (
                "Null paired differences near 0.08 may remain inconclusive in adverse "
                "prevalence cases."
            ),
        ],
        "guards": config["guards"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"status={payload['status']} test_runs={total_test_runs} "
        f"worst_auc_half_width={worst_auc_half_width:.3f} "
        f"brier_half_width={brier_half_width:.3f}"
    )
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
