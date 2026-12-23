from __future__ import annotations

from scripts.build_model_access_manifest import build_manifest


def test_complete_verified_download_marks_all_models_ready(tmp_path) -> None:
    gemma_dir = tmp_path / "gemma"
    gemma_dir.mkdir()
    config = {
        "local_models": {
            "qwen": {"model_id": "Qwen/Qwen3-8B", "revision": "qwen-rev"},
            "gemma": {"model_id": "google/gemma-3-12b-it", "revision": "gemma-rev"},
        }
    }
    local_models = {
        "Qwen/Qwen3-8B": {
            "hf_cache": True,
            "revisions": ["qwen-rev"],
            "size_on_disk": 10,
        }
    }
    download = {
        "repo_id": "google/gemma-3-12b-it",
        "revision": "gemma-rev",
        "local_dir": str(gemma_dir),
        "status": "COMPLETE",
        "access_check": {"passed": True},
        "token_value_recorded": False,
        "verification": {
            "passed": True,
            "expected_lfs_files": 2,
            "verified_lfs_files": 2,
            "verified_bytes": 20,
            "missing": [],
            "sha256_mismatches": [],
        },
    }

    manifest = build_manifest(config, local_models, download)

    assert manifest["status"] == "LOCAL_PILOT_MODELS_READY"
    assert manifest["models"]["google/gemma-3-12b-it"]["cached"] is True
    assert manifest["secret_values_recorded"] is False
    assert manifest["blocking_action"] is None


def test_incomplete_download_remains_blocked(tmp_path) -> None:
    config = {
        "local_models": {
            "gemma": {"model_id": "google/gemma-3-12b-it", "revision": "expected"}
        }
    }
    download = {
        "repo_id": "google/gemma-3-12b-it",
        "revision": "other",
        "local_dir": str(tmp_path / "missing"),
        "status": "FAILED",
        "token_value_recorded": False,
    }

    manifest = build_manifest(config, {}, download)

    assert manifest["status"] == "LOCAL_MODELS_INCOMPLETE"
    assert manifest["models"]["google/gemma-3-12b-it"]["cached"] is False
    assert manifest["blocking_action"]
