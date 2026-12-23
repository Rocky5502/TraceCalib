from __future__ import annotations

from pathlib import Path

import pytest
from huggingface_hub.errors import GatedRepoError

from scripts.download_pinned_model import error_payload, load_model


def test_load_model_uses_exact_revision(tmp_path: Path) -> None:
    config = tmp_path / "models.yaml"
    config.write_text(
        "local_models:\n  target:\n    model_id: owner/model\n    revision: deadbeef\n",
        encoding="utf-8",
    )
    assert load_model(config, "target") == {
        "model_id": "owner/model",
        "revision": "deadbeef",
    }


def test_load_model_rejects_unknown_key(tmp_path: Path) -> None:
    config = tmp_path / "models.yaml"
    config.write_text("local_models: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown local model key"):
        load_model(config, "missing")


def test_gated_error_is_classified_without_token() -> None:
    synthetic_token = "hf_" + "a" * 16
    payload = error_payload(GatedRepoError(f"denied for {synthetic_token}"))
    assert payload["category"] == "gated_access_denied"
    assert synthetic_token not in payload["message"]
    assert "[REDACTED_SECRET]" in payload["message"]
