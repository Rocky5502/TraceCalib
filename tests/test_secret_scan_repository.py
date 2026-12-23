from __future__ import annotations

from pathlib import Path

from scripts.secret_scan_repository import scan_paths


def test_scan_paths_reports_only_path_and_pattern(tmp_path: Path) -> None:
    safe = tmp_path / "safe.md"
    unsafe = tmp_path / "unsafe.txt"
    safe.write_text("HF_TOKEN=...\n", encoding="utf-8")
    unsafe.write_text("hf_" + "A" * 24, encoding="utf-8")

    payload = scan_paths(tmp_path, [safe, unsafe])

    assert payload["passed"] is False
    assert payload["finding_count"] == 1
    assert payload["findings"] == [
        {"path": "unsafe.txt", "pattern": "huggingface_token"}
    ]
    assert "A" * 24 not in str(payload)


def test_scan_paths_accepts_placeholder_and_skips_binary(tmp_path: Path) -> None:
    placeholder = tmp_path / "example.env"
    binary = tmp_path / "image.png"
    placeholder.write_text("OPENAI_API_KEY=...\n", encoding="utf-8")
    binary.write_bytes(("sk-" + "B" * 24).encode())

    payload = scan_paths(tmp_path, [placeholder, binary])

    assert payload["passed"] is True
    assert payload["files_scanned"] == 1


def test_scan_paths_detects_assigned_siliconflow_secret(tmp_path: Path) -> None:
    unsafe = tmp_path / "unsafe.env"
    variable = "SILICONFLOW" + "_API_KEY"
    fake_value = "synthetic" + "-fixture-value-123456"
    unsafe.write_text(f"{variable}={fake_value}\n", encoding="utf-8")

    payload = scan_paths(tmp_path, [unsafe])

    assert payload["passed"] is False
    assert payload["findings"] == [
        {"path": "unsafe.env", "pattern": "assigned_secret"}
    ]
