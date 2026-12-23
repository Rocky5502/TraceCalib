import pandas as pd
import pytest

from scripts.build_rq5_local_exploratory_table import (
    final_checkpoint_rows,
    render_latex,
)


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_rows = []
    comparison_rows = []
    for model, resolved in (
        ("qwen3_8b", 1),
        ("mistral_7b_instruct_v03", 0),
        ("gemma_3_12b_it", 4),
    ):
        metrics_rows.extend(
            [
                {
                    "target_model": model,
                    "checkpoint": 1.0,
                    "evaluation_mode": "held_out",
                    "valid_n": 48,
                    "resolved": resolved,
                    "auroc": 0.75 if resolved else None,
                    "ece": 0.10,
                },
                {
                    "target_model": model,
                    "checkpoint": 1.0,
                    "evaluation_mode": "in_family",
                    "valid_n": 48,
                    "resolved": resolved,
                    "auroc": 0.90 if resolved else None,
                    "ece": 0.12,
                },
            ]
        )
        comparison_rows.append(
            {
                "target_model": model,
                "checkpoint": 1.0,
                "auroc_retention": 0.833 if resolved else None,
                "auroc_retention_ci_low": 0.8 if resolved else None,
                "auroc_retention_ci_high": 0.9 if resolved else None,
                "ece_delta": -0.02,
            }
        )
    return pd.DataFrame(metrics_rows), pd.DataFrame(comparison_rows)


def test_render_final_checkpoint_with_single_class_missing_value() -> None:
    metrics, comparisons = _frames()
    rows = final_checkpoint_rows(metrics, comparisons)
    text = render_latex(rows)
    assert len(rows) == 3
    assert "Qwen3-8B" in text
    assert "Mistral-7B-Instruct-v0.3" in text
    assert r"\textemdash" in text
    assert "0.833 [0.800, 0.900]" in text


def test_rejects_incomplete_model_rows() -> None:
    metrics, comparisons = _frames()
    metrics = metrics.loc[metrics["target_model"] != "qwen3_8b"]
    with pytest.raises(ValueError, match="incomplete final-checkpoint"):
        final_checkpoint_rows(metrics, comparisons)
