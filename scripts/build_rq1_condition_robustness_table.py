"""Render sealed RQ1 controlled-condition results without refitting or retuning."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from tracecalib.evaluation.metrics import binary_metrics

CHECKPOINT = 0.5
TRACECALIB_METHOD = "tracecalib_se"
CONDITION_ORDER = (
    "clean",
    "ambiguous_specification",
    "retrieval_degradation",
)
CONDITION_LABELS = {
    "clean": "Clean",
    "ambiguous_specification": "Ambiguous specification",
    "retrieval_degradation": "Retrieval degradation",
}
METHOD_LABELS = {
    "sample_disagreement": "Sample disagreement",
    "scalar_temporal_model": "Scalar temporal",
    "self_consistency": "Self-consistency",
    "token_likelihood_entropy": "Likelihood entropy",
    "trajectory_statistics": "Trajectory statistics",
    "verbal_confidence": "Verbal confidence",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(predictions_path: Path, audit_path: Path, output_dir: Path) -> dict:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    expected_hash = audit["outputs"]["predictions"]["sha256"]
    actual_hash = _sha256(predictions_path)
    if actual_hash != expected_hash:
        raise ValueError("sealed prediction hash does not match the one-time TEST audit")
    if audit.get("fit_or_calibration_performed") or audit.get("retuning_performed"):
        raise ValueError("sealed TEST audit reports prohibited fitting or retuning")

    predictions = pd.read_parquet(predictions_path)
    required = {
        "run_id",
        "repository",
        "condition",
        "checkpoint",
        "method",
        "failure_probability",
        "failure",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"predictions missing required columns: {missing}")
    selected = predictions.loc[predictions["checkpoint"].eq(CHECKPOINT)].copy()
    if sorted(selected["condition"].unique()) != sorted(CONDITION_ORDER):
        raise ValueError("sealed predictions do not contain the three frozen conditions")
    if selected.duplicated(["run_id", "method"]).any():
        raise ValueError("duplicate run/method rows at the primary checkpoint")
    run_census = selected[["run_id", "repository", "condition", "failure"]].drop_duplicates()
    if len(run_census) != int(audit["test_runs"]):
        raise ValueError("primary-checkpoint run census does not match the sealed audit")

    rows: list[dict] = []
    all_metrics: list[dict] = []
    for condition in CONDITION_ORDER:
        condition_rows = selected.loc[selected["condition"].eq(condition)]
        census = run_census.loc[run_census["condition"].eq(condition)]
        metrics: dict[str, object] = {}
        for method, method_rows in condition_rows.groupby("method", sort=True):
            if len(method_rows) != len(census):
                raise ValueError(f"incomplete method coverage for {condition}/{method}")
            result = binary_metrics(
                method_rows["failure"].astype(int),
                method_rows["failure_probability"].astype(float),
            )
            metrics[method] = result
            all_metrics.append(
                {
                    "condition": condition,
                    "method": method,
                    "n": result.n,
                    "auroc": result.auroc,
                    "brier": result.brier,
                    "ece": result.ece,
                }
            )
        if TRACECALIB_METHOD not in metrics:
            raise ValueError(f"TraceCalib-SE predictions missing for {condition}")
        baseline_names = sorted(set(metrics) - {TRACECALIB_METHOD})
        if sorted(baseline_names) != sorted(METHOD_LABELS):
            raise ValueError(f"unexpected baseline set for {condition}: {baseline_names}")
        best_name = max(baseline_names, key=lambda name: (metrics[name].auroc, name))
        trace = metrics[TRACECALIB_METHOD]
        best = metrics[best_name]
        rows.append(
            {
                "condition": condition,
                "display": CONDITION_LABELS[condition],
                "n": len(census),
                "resolved": int(census["failure"].eq(0).sum()),
                "tracecalib_auroc": trace.auroc,
                "tracecalib_ece": trace.ece,
                "best_baseline": best_name,
                "best_baseline_display": METHOD_LABELS[best_name],
                "best_baseline_auroc": best.auroc,
                "best_baseline_ece": best.ece,
            }
        )

    frame = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "rq1_condition_robustness.csv"
    metrics_path = output_dir / "rq1_condition_metrics.long.csv"
    tex_path = output_dir / "rq1_condition_robustness.tex"
    json_path = output_dir / "rq1_condition_robustness.json"
    frame.to_csv(csv_path, index=False, float_format="%.6f", lineterminator="\n")
    pd.DataFrame(all_metrics).to_csv(
        metrics_path, index=False, float_format="%.6f", lineterminator="\n"
    )
    json_path.write_text(
        frame.to_json(orient="records", indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        r"\begin{tabularx}{\textwidth}{Xrrrrrr}",
        r"\toprule",
        (
            r"Condition & $n$ & Resolved & \multicolumn{2}{c}{TraceCalib-SE} & "
            r"\multicolumn{2}{c}{Best baseline} \\"
        ),
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r" & & & AUROC & ECE & Method (AUROC) & ECE \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            f"{row.display} & {row.n} & {row.resolved} & {row.tracecalib_auroc:.3f} & "
            f"{row.tracecalib_ece:.3f} & {row.best_baseline_display} "
            f"({row.best_baseline_auroc:.3f}) & {row.best_baseline_ece:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    payload = {
        "schema_version": "tracecalib-rq1-condition-robustness-v1",
        "status": "FINAL_DESCRIPTIVE_SEALED_TEST",
        "checkpoint": CHECKPOINT,
        "predictions": str(predictions_path),
        "predictions_sha256": actual_hash,
        "sealed_test_audit": str(audit_path),
        "sealed_test_audit_sha256": _sha256(audit_path),
        "fit_or_calibration_performed": False,
        "retuning_performed": False,
        "interpretation": (
            "descriptive condition-stratified analysis; each condition contains only one or "
            "two resolved runs, so no condition-specific superiority inference is made"
        ),
        "transfer_scope": (
            "agent/model-family and API portability are not estimated here and remain under RQ5"
        ),
        "outputs": {
            "summary_csv": {"path": str(csv_path), "sha256": _sha256(csv_path)},
            "long_csv": {"path": str(metrics_path), "sha256": _sha256(metrics_path)},
            "json": {"path": str(json_path), "sha256": _sha256(json_path)},
            "tex": {"path": str(tex_path), "sha256": _sha256(tex_path)},
        },
    }
    provenance_path = output_dir / "rq1_condition_robustness.provenance.json"
    provenance_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("artifacts/analysis/sealed_test_20261004/rq1_test_predictions.parquet"),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("artifacts/analysis/sealed_test_20261004/AUDIT.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis/rq1_condition_robustness"),
    )
    args = parser.parse_args()
    payload = build(args.predictions, args.audit, args.output_dir)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
