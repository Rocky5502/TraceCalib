from tracecalib.pilot.patches import (
    canonicalize_patch,
    filter_patch_paths,
    recover_file_paths,
)


def test_canonicalize_patch_maps_only_whitespace_to_empty() -> None:
    assert canonicalize_patch("\n \t") == ""
    patch = "diff --git a/a.py b/a.py\n"
    assert canonicalize_patch(patch) == patch


def test_filter_patch_paths_removes_only_benchmark_baseline_delta() -> None:
    patch = (
        "diff --git a/pyproject.toml b/pyproject.toml\n"
        "--- a/pyproject.toml\n+++ b/pyproject.toml\n@@ -1 +1 @@\n-old\n+image\n"
        "diff --git a/src/real.py b/src/real.py\n"
        "--- a/src/real.py\n+++ b/src/real.py\n@@ -1 +1 @@\n-old\n+agent\n"
    )
    filtered, removed = filter_patch_paths(patch, {"pyproject.toml"})
    assert removed == ["pyproject.toml"]
    assert "pyproject.toml" not in filtered
    assert "src/real.py" in filtered


def test_recover_file_paths_uses_directory_context_without_inventing_files() -> None:
    response = "Directory: astropy/units/\n- core.py\n- missing.py\n"
    known = ["astropy/units/core.py", "astropy/units/quantity.py"]
    assert recover_file_paths(response, known) == ["astropy/units/core.py"]
