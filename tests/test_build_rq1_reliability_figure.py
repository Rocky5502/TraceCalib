import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_rq1_reliability_figure import aggregate, build
from tracecalib.evaluation.metrics import expected_calibration_error


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    rows = []
    for method, offset in (("tracecalib_se", 0.0), ("verbal_confidence", 0.03)):
        for index in range(20):
            probability = min(0.98, 0.45 + 0.025 * index + offset)
            rows.append(
                {
                    "run_id": f"run-{index:02d}",
                    "repository": f"repo-{index % 4}",
                    "checkpoint": 1.0,
                    "method": method,
                    "failure_probability": probability,
                    "failure": int(index not in {2, 11}),
                }
            )
    predictions = pd.DataFrame(rows)
    prediction_path = tmp_path / "predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    metric_rows = []
    for method, group in predictions.groupby("method"):
        metric_rows.append(
            {
                "method": method,
                "checkpoint": 1.0,
                "ece": expected_calibration_error(
                    group["failure"], group["failure_probability"], bins=10
                ),
            }
        )
    metrics_path = tmp_path / "metrics.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps({"status": "SEALED_TEST_EVALUATED_ONCE", "test_runs": 20}),
        encoding="utf-8",
    )
    return prediction_path, metrics_path, audit_path


def test_build_writes_source_locked_reliability_artifacts(tmp_path: Path) -> None:
    predictions, metrics, audit = _fixture(tmp_path)
    metadata = build(predictions, metrics, audit, tmp_path / "out")
    assert metadata["status"] == "FINAL_SEALED_TEST_RELIABILITY"
    assert metadata["fit_or_calibration_performed"] is False
    assert metadata["retuning_performed"] is False
    assert (tmp_path / "out" / "fig6_rq1_reliability.pdf").read_bytes().startswith(b"%PDF")
    result = pd.read_csv(tmp_path / "out" / "rq1_reliability_bins.csv")
    assert set(result["method"]) == {"tracecalib_se", "verbal_confidence"}
    assert (result["n"] > 0).all()
    assert (result["ci_low"] <= result["observed_failure_rate"]).all()
    assert (result["observed_failure_rate"] <= result["ci_high"]).all()


def test_aggregate_rejects_metric_binning_mismatch(tmp_path: Path) -> None:
    predictions_path, metrics_path, audit_path = _fixture(tmp_path)
    predictions = pd.read_parquet(predictions_path)
    metrics = pd.read_csv(metrics_path)
    metrics.loc[metrics["method"] == "tracecalib_se", "ece"] += 0.01
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="do not reproduce frozen ECE"):
        aggregate(predictions, metrics, audit)
