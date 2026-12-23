import json
from pathlib import Path

import pandas as pd

from scripts.render_rq1_sealed_results import render


def test_renders_seven_method_table_and_report(tmp_path: Path) -> None:
    rows = []
    for checkpoint in (0.25, 0.5, 0.75, 1.0):
        for index in range(7):
            rows.append({
                "method": f"method_{index}", "checkpoint": checkpoint,
                "auroc": 0.5 + index / 100, "auroc_lower": 0.4, "auroc_upper": 0.7,
                "auprc": 0.6, "brier": 0.2, "nll": 0.6, "ece": 0.1, "ace": 0.1,
            })
    metrics = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(metrics, index=False)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({
        "status": "SEALED_TEST_EVALUATED_ONCE", "test_runs": 143, "test_tasks": 8,
        "test_repositories": 4, "resolved": 5, "valid_agent_failures": 138,
    }), encoding="utf-8")
    provenance = {
        "analysis_commit": "abc", "run_manifest_sha256": "1" * 64,
        "dataset_revision": "dataset", "model_revision": "models",
        "agent_revision": "agents", "protocol_freeze_id": "protocol",
        "generated_at_utc": "2026-10-04T00:00:00Z",
    }
    result = render(metrics, audit, tmp_path / "out", provenance)
    assert result["status"] == "RENDERED"
    assert (tmp_path / "out" / "failure_prediction.tex").exists()
    assert "highest final-checkpoint AUROC" in (tmp_path / "out" / "RQ1_REPORT.md").read_text()
