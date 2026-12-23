import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_rq1_early_warning_table import CHECKPOINTS, METHOD_ORDER, build


def _fixtures(
    tmp_path: Path, status: str = "SEALED_TEST_EVALUATED_ONCE"
) -> tuple[Path, Path, Path]:
    rows = []
    for checkpoint_index, checkpoint in enumerate(CHECKPOINTS):
        for method_index, method in enumerate(METHOD_ORDER):
            rows.append(
                {
                    "method": method,
                    "checkpoint": checkpoint,
                    "n": 143,
                    "auroc": 0.50 + 0.01 * method_index + 0.02 * checkpoint_index,
                    "auprc": 0.90,
                    "brier": 0.05,
                    "ece": 0.04 + 0.001 * method_index,
                }
            )
    metrics = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(metrics, index=False)
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps({"status": status, "test_runs": 143, "test_repositories": 4}),
        encoding="utf-8",
    )
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "analysis_commit": "abc",
                "run_manifest_sha256": "1" * 64,
                "dataset_revision": "dataset",
                "model_revision": "models",
                "agent_revision": "agents",
                "protocol_freeze_id": "protocol",
            }
        ),
        encoding="utf-8",
    )
    return metrics, audit, provenance


def test_builds_complete_source_backed_table(tmp_path: Path) -> None:
    metrics, audit, provenance = _fixtures(tmp_path)
    out = tmp_path / "out"
    result = build(metrics, audit, provenance, out)
    assert result["status"] == "FINAL_SOURCE_BACKED"
    assert result["methods"] == 7
    assert result["checkpoints"] == 4
    compact = pd.read_csv(out / "rq1_early_warning_compact.csv")
    assert compact["method"].tolist() == list(METHOD_ORDER)
    assert compact["n"].eq(143).all()
    latex = (out / "rq1_early_warning.tex").read_text(encoding="utf-8")
    assert "\\method" in latex
    assert "\\XX" not in latex
    assert "|" not in latex
    long = pd.read_csv(out / "early_warning.long.csv")
    assert len(long) == 28
    assert long[["alert_precision", "median_lead_steps", "median_lead_minutes"]].isna().all().all()


def test_rejects_nonterminal_audit(tmp_path: Path) -> None:
    metrics, audit, provenance = _fixtures(tmp_path, status="NOT_EVALUATED")
    with pytest.raises(ValueError, match="not terminal"):
        build(metrics, audit, provenance, tmp_path / "out")
