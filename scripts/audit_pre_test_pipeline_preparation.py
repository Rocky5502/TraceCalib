"""Freeze and audit non-data-dependent RQ1/RQ3 pre-TEST preparation."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RQ1_METHODS = {
    "verbal_confidence",
    "token_likelihood_entropy",
    "self_consistency",
    "sample_disagreement",
    "trajectory_statistics",
    "scalar_temporal_model",
    "tracecalib_se",
}
EXPECTED_RQ3_POLICIES = {
    "always_continue",
    "fixed_retry",
    "test_failure_only_repair",
    "final_confidence_abstention",
    "stage_blind_conformal",
    "random_matched_budget",
    "matched_more_compute",
    "tracecalib_stage_aware",
    "oracle_stage_controller",
}
EXPECTED_COST_DIMENSIONS = {
    "input_tokens",
    "output_tokens",
    "tests",
    "wall_seconds",
    "provider_cost_usd",
    "local_gpu_seconds",
    "local_cpu_seconds",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def load_yaml(relative: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))


def audit() -> dict[str, Any]:
    rq1 = load_json("artifacts/frozen/rq1_implementation_readiness.json")
    rq3 = load_yaml("configs/experiments/rq3.yaml")
    tables = load_yaml("configs/results.yaml")["tables"]
    figures = load_yaml("configs/final_figures.yaml")["figures"]
    action_audit = load_json("artifacts/rq3/action_hook_audit.json")

    rq1_methods = rq1.get("methods") or {}
    rq1_checks = {
        "seven_method_registry_exact": set(rq1_methods) == EXPECTED_RQ1_METHODS,
        "all_methods_ready": all(row.get("status") == "READY" for row in rq1_methods.values()),
        "feature_schemas_nonempty": all(
            row.get("feature_contract") for row in rq1_methods.values()
        ),
        "checkpoints_frozen": rq1.get("checkpoint_support") == [0.25, 0.5, 0.75, 1.0],
        "train_only_fit": all(row.get("fit_partition") == "train" for row in rq1_methods.values()),
        "calibration_only_calibration": all(
            row.get("calibration_partition") == "calibration" for row in rq1_methods.values()
        ),
        "test_leakage_hard_fails": all(
            all((row.get("leakage_guard") or {}).values()) for row in rq1_methods.values()
        ),
        "fixed_learned_preprocessing": all(
            rq1_methods[name]["hyperparameter_protocol"].get("preprocessing")
            == "StandardScaler fit on TRAIN"
            and rq1_methods[name]["hyperparameter_protocol"].get("search") == "none"
            and rq1_methods[name]["hyperparameter_protocol"].get("random_seed") == 20260825
            for name in ("scalar_temporal_model", "tracecalib_se")
        ),
        "rq1_table_schemas_frozen": all(
            tables[name].get("manuscript_slot") and tables[name].get("output_stem")
            for name in ("failure_prediction", "early_warning", "condition_robustness")
        ),
        "rq1_figure_schemas_frozen": all(
            figures[name].get("required_columns") and figures[name].get("manuscript_slot")
            for name in ("rq1_early_warning", "rq1_reliability")
        ),
    }

    selection = rq3.get("candidate_selection") or {}
    rq3_checks = {
        "nine_policy_registry_exact": set(rq3.get("policies") or []) == EXPECTED_RQ3_POLICIES,
        "threshold_grids_frozen": all(
            selection.get(name)
            for name in (
                "risk_threshold_grid",
                "final_confidence_threshold_grid",
                "stage_confidence_threshold_grid",
            )
        ),
        "threshold_objective_and_ties_frozen": bool(
            selection.get("binary_threshold_objective")
            and selection.get("risk_tie_break")
            and selection.get("final_confidence_tie_break")
        ),
        "randomization_procedure_frozen": bool(
            selection.get("random_seed_derivation") and selection.get("random_seed_domain")
        ),
        "cost_vector_schema_frozen": set((rq3.get("cost_contract") or {}).get("dimensions") or [])
        == EXPECTED_COST_DIMENSIONS,
        "matched_budget_tolerance_frozen": (rq3.get("cost_contract") or {}).get(
            "matched_budget_relative_tolerance"
        )
        == 0.05,
        "agentless_replan_explicitly_unsupported": action_audit.get("agentless_replan")
        == "UNSUPPORTED",
        "test_tuning_forbidden": (rq3.get("policy_rules") or {}).get(
            "test_outcome_tuning_allowed"
        )
        is False,
        "rq3_table_schemas_frozen": all(
            tables[name].get("manuscript_slot") and tables[name].get("output_stem")
            for name in ("selective_control", "action_effectiveness")
        ),
        "rq3_figure_schema_frozen": bool(
            figures["rq3_frontiers"].get("required_columns")
            and figures["rq3_frontiers"].get("manuscript_slot")
        ),
    }

    tracked_inputs = [
        "artifacts/frozen/rq1_implementation_readiness.json",
        "configs/experiments/rq3.yaml",
        "configs/results.yaml",
        "configs/final_figures.yaml",
        "src/tracecalib/analysis/rq1_models.py",
        "src/tracecalib/control/rq3.py",
        "src/tracecalib/control/rq3_calibration.py",
        "src/tracecalib/evaluation/rq3.py",
        "scripts/freeze_rq3_cost_vector.py",
        "scripts/freeze_rq3_thresholds.py",
        "scripts/build_rq3_matched_budget_manifest.py",
        "scripts/render_final_figure.py",
    ]
    all_checks = {**rq1_checks, **rq3_checks}
    return {
        "schema_version": 1,
        "status": "READY_AWAITING_TRAIN_CAL_POPULATION" if all(all_checks.values()) else "FAIL",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "NON_DATA_DEPENDENT_PRE_TEST_PREPARATION_ONLY",
        "test_outcomes_opened": False,
        "rq1": {"checks": rq1_checks, "method_count": len(rq1_methods)},
        "rq3": {"checks": rq3_checks, "policy_count": len(rq3.get("policies") or [])},
        "checks_passed": sum(all_checks.values()),
        "checks_total": len(all_checks),
        "data_dependent_pending": [
            "terminal T12 acceptance and actual TRAIN/CAL gate closure",
            "final TRAIN and CAL manifest freezes",
            "TRAIN-only model fitting",
            "CAL-only calibration and threshold selection",
            "cost-vector values from eligible TRAIN/CAL resource observations",
            "final policy/configuration hashes",
            "PRE_TEST_FREEZE_AUDIT PASS",
        ],
        "input_sha256": {path: sha256(ROOT / path) for path in tracked_inputs},
    }


def render_report(result: dict[str, Any]) -> str:
    def rows(section: str) -> str:
        checks = result[section]["checks"]
        return "\n".join(
            f"| {name.replace('_', ' ')} | {'PASS' if passed else 'FAIL'} |"
            for name, passed in checks.items()
        )

    pending = "\n".join(f"- {item}" for item in result["data_dependent_pending"])
    return f"""# Pre-TEST pipeline preparation audit

Status: **{result['status']}**

Scope: non-data-dependent RQ1/RQ3 preparation only. TEST remains sealed; this is not the final
`PRE_TEST_FREEZE_AUDIT` and authorizes no TEST access.

Checks passed: **{result['checks_passed']} / {result['checks_total']}**

## RQ1

| Check | Result |
|---|---|
{rows('rq1')}

## RQ3

| Check | Result |
|---|---|
{rows('rq3')}

## Data-dependent work still required

{pending}

The machine-readable artifact binds the exact source/configuration hashes. No empirical result,
fitted object, calibrated threshold, cost weight, or TEST outcome was generated by this audit.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts/frozen/pre_test_pipeline_preparation.json",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports/PRE_TEST_PIPELINE_PREPARATION_AUDIT.md",
    )
    args = parser.parse_args()
    result = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(args.out.suffix + ".sha256").write_text(
        sha256(args.out) + "\n", encoding="ascii"
    )
    args.report.write_text(render_report(result), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "checks_passed", "checks_total")}))
    if result["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
