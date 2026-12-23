import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("reportlab")

from scripts.render_final_figure import render


def _provenance(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "analysis_commit": "abc123",
                "run_manifest_sha256": "1" * 64,
                "protocol_freeze_id": "swebench-core-v1.5",
                "generated_at_utc": "2026-09-09T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    return path


def test_rq1_vector_pdf_and_provenance(tmp_path: Path) -> None:
    source = tmp_path / "early.csv"
    pd.DataFrame(
        [
            {
                "method": "fixture",
                "checkpoint": checkpoint,
                "risk": checkpoint,
                "ci_low": max(0.0, checkpoint - 0.05),
                "ci_high": min(1.0, checkpoint + 0.05),
                "n": 10,
            }
            for checkpoint in (0.25, 0.5, 0.75, 1.0)
        ]
    ).to_csv(source, index=False)
    output = tmp_path / "fig5_rq1_early_warning.pdf"

    metadata = render("rq1_early_warning", source, output, _provenance(tmp_path / "p.json"))
    second = tmp_path / "second" / "fig5_rq1_early_warning.pdf"
    render("rq1_early_warning", source, second, tmp_path / "p.json")

    assert output.read_bytes().startswith(b"%PDF-")
    assert output.read_bytes() == second.read_bytes()
    assert metadata["manuscript_slot"] == "fig:rq1-early-warning"
    assert output.with_suffix(".provenance.json").is_file()


def test_reliability_vector_pdf(tmp_path: Path) -> None:
    source = tmp_path / "reliability.csv"
    pd.DataFrame(
        [
            {
                "method": "fixture",
                "predicted_probability": probability,
                "observed_failure_rate": probability,
                "ci_low": max(0.0, probability - 0.05),
                "ci_high": min(1.0, probability + 0.05),
                "n": 10,
            }
            for probability in (0.1, 0.3, 0.5, 0.7, 0.9)
        ]
    ).to_csv(source, index=False)
    output = tmp_path / "fig6_rq1_reliability.pdf"

    metadata = render("rq1_reliability", source, output, _provenance(tmp_path / "p.json"))

    assert output.read_bytes().startswith(b"%PDF-")
    assert metadata["manuscript_slot"] == "fig:rq1-reliability"


def test_portability_vector_pdf_and_schema_guard(tmp_path: Path) -> None:
    source = tmp_path / "portability.csv"
    pd.DataFrame(
        [
            {
                "target_model": "fixture",
                "access_regime": "local",
                "auroc_delta": -0.02,
                "auroc_ci_low": -0.04,
                "auroc_ci_high": 0.0,
                "ece_delta": 0.01,
                "ece_ci_low": 0.0,
                "ece_ci_high": 0.02,
                "valid_n": 10,
            }
        ]
    ).to_csv(source, index=False)
    output = tmp_path / "fig11_rq5_model_portability.pdf"
    provenance = _provenance(tmp_path / "p.json")

    render("rq5_portability", source, output, provenance)
    assert output.read_bytes().startswith(b"%PDF-")

    pd.DataFrame([{"target_model": "missing"}]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Missing frozen figure columns"):
        render("rq5_portability", source, output, provenance)


def test_rq3_frontier_vector_pdf_and_panel_guard(tmp_path: Path) -> None:
    source = tmp_path / "rq3.csv"
    rows = []
    for panel in ("success_cost", "risk_coverage"):
        for series in ("baseline", "tracecalib"):
            for x in (0.25, 0.5, 0.75, 1.0):
                y = 0.2 + 0.5 * x
                rows.append(
                    {
                        "panel": panel,
                        "series": series,
                        "x": x,
                        "y": y,
                        "ci_low": max(0.0, y - 0.05),
                        "ci_high": min(1.0, y + 0.05),
                        "n": 10,
                    }
                )
    pd.DataFrame(rows).to_csv(source, index=False)
    output = tmp_path / "fig9_rq3_selective_control.pdf"
    provenance = _provenance(tmp_path / "p.json")

    metadata = render("rq3_frontiers", source, output, provenance)
    assert output.read_bytes().startswith(b"%PDF-")
    assert metadata["manuscript_slot"] == "fig:rq3-frontiers"

    pd.DataFrame([row for row in rows if row["panel"] == "success_cost"]).to_csv(
        source, index=False
    )
    with pytest.raises(ValueError, match="panels must be"):
        render("rq3_frontiers", source, output, provenance)


def test_rq2_decomposition_vector_pdf_and_row_sum_guard(tmp_path: Path) -> None:
    source = tmp_path / "rq2.csv"
    rows = [
        {"true_stage": true, "predicted_stage": predicted, "proportion": value, "n": 10}
        for true, values in (("retrieval", (0.8, 0.2)), ("planning", (0.3, 0.7)))
        for predicted, value in zip(("retrieval", "planning"), values, strict=True)
    ]
    pd.DataFrame(rows).to_csv(source, index=False)
    output = tmp_path / "fig7_rq2_decomposition.pdf"
    provenance = _provenance(tmp_path / "p.json")

    metadata = render("rq2_decomposition", source, output, provenance)
    assert output.read_bytes().startswith(b"%PDF-")
    assert metadata["manuscript_slot"] == "fig:rq2-decomposition"

    invalid = pd.DataFrame(rows)
    invalid.loc[0, "proportion"] = 0.4
    invalid.to_csv(source, index=False)
    with pytest.raises(ValueError, match="rows must sum to one"):
        render("rq2_decomposition", source, output, provenance)


def test_rq4_adjusted_association_vector_pdf_and_positive_guard(tmp_path: Path) -> None:
    source = tmp_path / "rq4.csv"
    rows = [
        {
            "category": category,
            "outcome": outcome,
            "effect": 1.2,
            "ci_low": 1.0,
            "ci_high": 1.4,
            "n": 20,
        }
        for category in ("retrieval", "testing")
        for outcome in ("merge", "revision")
    ]
    pd.DataFrame(rows).to_csv(source, index=False)
    output = tmp_path / "fig10_rq4_adjusted_associations.pdf"
    provenance = _provenance(tmp_path / "p.json")

    metadata = render("rq4_adjusted_associations", source, output, provenance)
    assert output.read_bytes().startswith(b"%PDF-")
    assert metadata["manuscript_slot"] == "fig:rq4-external-validation"

    invalid = pd.DataFrame(rows)
    invalid.loc[0, "ci_low"] = 0.0
    invalid.to_csv(source, index=False)
    with pytest.raises(ValueError, match="must be positive"):
        render("rq4_adjusted_associations", source, output, provenance)
