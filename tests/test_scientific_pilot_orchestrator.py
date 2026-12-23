from pathlib import Path

import pytest

from scripts.run_scientific_pilot import _resolve_snapshot, _wsl_path


def test_wsl_path_does_not_dereference_linux_virtualenv_symlink(monkeypatch) -> None:
    def refuse_resolve(self: Path, *args: object, **kwargs: object) -> Path:
        raise OSError("Windows cannot dereference the WSL symlink")

    monkeypatch.setattr(Path, "resolve", refuse_resolve)
    converted = _wsl_path(Path(".venv-harness-wsl/bin/python"))

    assert converted.startswith("/mnt/")
    assert converted.endswith("/.venv-harness-wsl/bin/python")


def test_resolve_snapshot_requires_the_exact_recorded_revision() -> None:
    revision = "abc123"
    manifest = {
        "Example/Model": {
            "revisions": [revision],
            "snapshot_paths": [f"/mnt/c/cache/models--Example--Model/snapshots/{revision}"],
        }
    }

    assert _resolve_snapshot(manifest, "Example/Model", revision).endswith(f"/snapshots/{revision}")
    with pytest.raises(ValueError, match="Exact cached revision"):
        _resolve_snapshot(manifest, "Example/Model", "different")
