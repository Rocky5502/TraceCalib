import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.render_rq1_early_warning_figure import CHECKPOINTS, METHODS, render


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    rows = []
    for method_index, method in enumerate(METHODS):
        for checkpoint in CHECKPOINTS:
            value = 0.45 + 0.04 * method_index + 0.05 * checkpoint
            rows.append(
                {
                    "checkpoint": checkpoint,
                    "method": method,
                    "auroc": value,
                    "auroc_lower": value - 0.03,
                    "auroc_upper": value + 0.03,
                }
            )
    metrics = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(metrics, index=False)
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps({"status": "SEALED_TEST_EVALUATED_ONCE", "test_runs": 143}),
        encoding="utf-8",
    )
    return metrics, audit


def test_render_creates_deterministic_vector_figure(tmp_path: Path) -> None:
    metrics, audit = _inputs(tmp_path)
    output = tmp_path / "figure.pdf"
    metadata = render(metrics, output, audit)
    assert output.read_bytes().startswith(b"%PDF")
    assert metadata["rows"] == 28
    assert metadata["fit_or_calibration_performed"] is False
    assert metadata["retuning_performed"] is False
    assert output.with_suffix(".provenance.json").exists()


def test_render_rejects_incomplete_checkpoint_matrix(tmp_path: Path) -> None:
    metrics, audit = _inputs(tmp_path)
    frame = pd.read_csv(metrics).iloc[:-1]
    frame.to_csv(metrics, index=False)
    with pytest.raises(ValueError, match="one row per frozen method/checkpoint"):
        render(metrics, tmp_path / "figure.pdf", audit)
