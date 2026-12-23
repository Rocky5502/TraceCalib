from pathlib import Path

from scripts.audit_cpu_human_gates import EXPECTED_RQ2_DISTRIBUTION, _column_index


def test_excel_column_index() -> None:
    assert _column_index("A1") == 0
    assert _column_index("Z9") == 25
    assert _column_index("AA17") == 26


def test_terminal_distribution_sums_to_census() -> None:
    assert sum(EXPECTED_RQ2_DISTRIBUTION.values()) == 127
    assert "specification" not in EXPECTED_RQ2_DISTRIBUTION
    assert "other" not in EXPECTED_RQ2_DISTRIBUTION


def test_expected_handoff_files_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "reports/GPU_RESUME_HANDOFF.md").exists()
    assert (root / "reports/RQ4_ACTOR_HUMAN_HANDOFF.md").exists()
