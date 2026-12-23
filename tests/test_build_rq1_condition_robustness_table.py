from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.build_rq1_condition_robustness_table import CONDITION_ORDER, build


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_uses_only_frozen_primary_checkpoint(tmp_path: Path) -> None:
    rows: list[dict] = []
    methods = [
        "tracecalib_se",
        "sample_disagreement",
        "scalar_temporal_model",
        "self_consistency",
        "token_likelihood_entropy",
        "trajectory_statistics",
        "verbal_confidence",
    ]
    for condition_index, condition in enumerate(CONDITION_ORDER):
        for run_index, failure in enumerate((0, 1)):
            run_id = f"{condition}-{run_index}"
            for method_index, method in enumerate(methods):
                probability = 0.2 if failure == 0 else 0.8
                if method == "sample_disagreement":
                    probability = 1.0 - probability
                rows.append(
                    {
                        "run_id": run_id,
                        "repository": f"repo-{condition_index}",
                        "condition": condition,
                        "checkpoint": 0.5,
                        "method": method,
                        "failure_probability": probability + method_index * 0.001,
                        "failure": failure,
                    }
                )
                rows.append({**rows[-1], "checkpoint": 1.0})
    predictions = tmp_path / "predictions.parquet"
    pd.DataFrame(rows).to_parquet(predictions, index=False)
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "test_runs": 6,
                "fit_or_calibration_performed": False,
                "retuning_performed": False,
                "outputs": {"predictions": {"sha256": _sha256(predictions)}},
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "output"
    payload = build(predictions, audit, output)
    summary = pd.read_csv(output / "rq1_condition_robustness.csv")

    assert payload["checkpoint"] == 0.5
    assert len(summary) == 3
    assert summary["n"].tolist() == [2, 2, 2]
    assert summary["resolved"].tolist() == [1, 1, 1]
    assert set(summary["best_baseline"]) == {"verbal_confidence"}
    latex = (output / "rq1_condition_robustness.tex").read_text(encoding="utf-8")
    assert "TraceCalib-SE" in latex
    assert "Best baseline" in latex
    assert "\\\\\n\\midrule" in latex
