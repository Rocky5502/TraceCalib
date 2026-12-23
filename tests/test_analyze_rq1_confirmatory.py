from pathlib import Path

import pandas as pd

from scripts.analyze_rq1_confirmatory import analyze


def _predictions() -> pd.DataFrame:
    rows = []
    methods = [
        "tracecalib_se",
        "verbal_confidence",
        "scalar_temporal",
        "trajectory_statistics",
        "self_consistency",
        "likelihood_entropy",
        "sample_disagreement",
    ]
    for checkpoint in (0.25, 0.50, 0.75, 1.00):
        for repository_index in range(4):
            for run_index, failure in enumerate((0, 1, 1, 1)):
                for method_index, method in enumerate(methods):
                    if method == "tracecalib_se":
                        probability = 0.15 if failure == 0 else 0.85
                    else:
                        probability = 0.35 + method_index * 0.01 if failure == 0 else 0.65
                    rows.append(
                        {
                            "run_id": f"r{repository_index}-{run_index}",
                            "task_id": f"t{repository_index}-{run_index}",
                            "repository": f"repo-{repository_index}",
                            "checkpoint": checkpoint,
                            "method": method,
                            "failure_probability": probability,
                            "failure": failure,
                        }
                    )
    return pd.DataFrame(rows)


def test_confirmatory_analysis_covers_all_frozen_comparisons(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.parquet"
    _predictions().to_parquet(predictions, index=False)
    result = analyze(predictions, tmp_path / "out", resamples=100, seed=7)
    assert result["status"] == "CONFIRMATORY_ANALYSIS_COMPLETE"
    assert result["comparisons"] == 48
    assert result["primary_comparisons"] == 12
    table = pd.read_csv(tmp_path / "out" / "rq1_confirmatory_comparisons.csv")
    primary = table[table["primary_family"]]
    assert primary["adjusted_p"].notna().all()
    assert table[~table["primary_family"]]["adjusted_p"].isna().all()
    assert (primary["repository_count"] == 4).all()
    assert (tmp_path / "out" / "RQ1_CONFIRMATORY_REPORT.md").exists()
    latex = (tmp_path / "out" / "rq1_confirmatory.tex").read_text(encoding="utf-8")
    assert "Prespecified paired RQ1 comparisons" in latex
    assert "Verbal confidence" in latex
