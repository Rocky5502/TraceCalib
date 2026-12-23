from __future__ import annotations

from pathlib import Path

import pytest

from scripts.preflight_api_gateway import candidate_models, load_secret


def test_load_secret_accepts_one_unlabeled_value(tmp_path: Path) -> None:
    path = tmp_path / "key.txt"
    path.write_text("  secret-value  \n", encoding="utf-8")
    assert load_secret(path) == "secret-value"


@pytest.mark.parametrize("contents", ["", "A=secret\n", "one\ntwo\n"])
def test_load_secret_rejects_ambiguous_formats(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "key.txt"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        load_secret(path)


def test_candidate_models_reads_exact_ids(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "api_reference_models:\n  openai:\n    model_id: gpt-exact\n",
        encoding="utf-8",
    )
    assert candidate_models(path) == {"openai": "gpt-exact"}
