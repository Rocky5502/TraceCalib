"""Repeat the frozen RQ1 primary comparisons after the Amendment 03 block exclusion."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from scripts.analyze_rq1_confirmatory import (
    CHECKPOINTS,
    PRIMARY_CHECKPOINT,
    RESAMPLES,
    SEED,
    TRACE_METHOD,
    _compare,
    _sha256,
)
from tracecalib.evaluation.statistics import holm_adjust


def analyze(repo: Path, output: Path) -> dict:
    sealed = repo / "artifacts/analysis/sealed_test_20261004"
    audit = json.loads((sealed / "AUDIT.json").read_text(encoding="utf-8"))
    predictions_path = sealed / "rq1_test_predictions.parquet"
    predictions_sha256 = _sha256(predictions_path)
    if (
        audit["status"] != "SEALED_TEST_EVALUATED_ONCE"
        or audit["outputs"]["predictions"]["sha256"] != predictions_sha256
        or audit["fit_or_calibration_performed"]
        or audit["retuning_performed"]
    ):
        raise ValueError("one-time RQ1 prediction or evaluation integrity check failed")

    protocol_path = (
        repo
        / "artifacts/protocol_amendments"
        / "swebench-core-v1.5-amendment-03-context-screening.json"
    )
    protocol_sha256 = _sha256(protocol_path)
    protocol_digest = protocol_path.with_suffix(".json.sha256").read_text(encoding="utf-8")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (
        protocol_sha256 != protocol_digest.split()[0]
        or protocol["status"] != "FROZEN"
        or not protocol["no_outcome_selection"]
        or protocol["sensitivity_analysis"]["fabricate_missing_outcome"]
    ):
        raise ValueError("frozen Amendment 03 matched-block contract failed integrity checks")

    predictions = pd.read_parquet(predictions_path)
    primary = predictions.loc[predictions["checkpoint"].eq(PRIMARY_CHECKPOINT)]
    block_columns = ["task_id", "condition", "seed"]
    cohort = primary[["run_id", "repository", "failure", *block_columns]].drop_duplicates()
    if len(cohort) != cohort["run_id"].nunique() or len(cohort) != audit["test_runs"]:
        raise ValueError("primary prediction cohort differs from the sealed census")
    exclusions = protocol["exclusions"]
    if set(cohort["run_id"]).intersection(row["planned_run_id"] for row in exclusions):
        raise ValueError("a governed technical exclusion appears in the accepted census")
    blocks = pd.DataFrame(
        [(row["instance_id"], row["condition"], row["seed"]) for row in exclusions],
        columns=block_columns,
    ).drop_duplicates()
    removed = cohort.merge(blocks, on=block_columns, how="inner", validate="many_to_one")
    retained = cohort.loc[~cohort["run_id"].isin(removed["run_id"])]
    subset = primary.loc[primary["run_id"].isin(retained["run_id"])]

    original_path = sealed / "confirmatory/rq1_confirmatory_comparisons.csv"
    original = pd.read_csv(original_path).loc[lambda rows: rows["primary_family"]]
    baselines = sorted(set(primary["method"]) - {TRACE_METHOD})
    if (
        len(baselines) != 6
        or len(original) != 12
        or set(original["baseline"]) != set(baselines)
        or set(subset["failure"]) != {0, 1}
        or not subset.groupby("method")["run_id"].nunique().eq(len(retained)).all()
        or set(primary["method"]) != set(subset["method"])
    ):
        raise ValueError("the sensitivity subset lacks the full paired design and outcome classes")

    results = pd.DataFrame(
        [
            asdict(
                _compare(
                    subset,
                    PRIMARY_CHECKPOINT,
                    baseline,
                    metric,
                    resamples=RESAMPLES,
                    seed=SEED + 100 * CHECKPOINTS.index(PRIMARY_CHECKPOINT) + 10 * i + j,
                )
            )
            for i, baseline in enumerate(baselines)
            for j, metric in enumerate(("auroc", "brier"))
        ]
    )
    for metric in ("auroc", "brier"):
        mask = results["metric"].eq(metric)
        results.loc[mask, "adjusted_p"] = holm_adjust(results.loc[mask, "raw_p"])
    results["reject_holm_0_05"] = results["adjusted_p"].lt(0.05)
    results = results.merge(
        original[["baseline", "metric", "improvement", "adjusted_p"]].rename(
            columns={"improvement": "original_improvement", "adjusted_p": "original_adjusted_p"}
        ),
        on=["baseline", "metric"],
        validate="one_to_one",
    )
    if len(results) != 12:
        raise ValueError("the sensitivity comparisons did not pair with all original contrasts")

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "rq1_amendment03_matched_block.csv"
    results.to_csv(csv_path, index=False)
    summary = {
        "status": "COMPLETE_PRESPECIFIED_SENSITIVITY",
        "checkpoint": PRIMARY_CHECKPOINT,
        "test_runs_before": len(cohort),
        "test_runs_removed": len(removed),
        "test_runs_after": len(retained),
        "resolved_after": int(retained["failure"].eq(0).sum()),
        "repositories_after": int(retained["repository"].nunique()),
        "comparisons": len(results),
        "holm_rejections_before": int(original["adjusted_p"].lt(0.05).sum()),
        "holm_rejections_after": int(results["reject_holm_0_05"].sum()),
        "bootstrap_resamples": RESAMPLES,
        "confidence_intervals": "95% repository-cluster percentile bootstrap",
        "randomization_test": "exact paired repository-level method-label swap",
        "multiplicity": "Holm within each prespecified six-comparison metric family",
        "source_prediction_sha256": predictions_sha256,
        "original_comparison_sha256": _sha256(original_path),
        "amendment_sha256": protocol_sha256,
        "comparisons_sha256": _sha256(csv_path),
        "additional_inference_fitting_calibration_or_threshold_selection": False,
    }
    (output / "rq1_amendment03_matched_block.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.repo, args.out)))


if __name__ == "__main__":
    main()
