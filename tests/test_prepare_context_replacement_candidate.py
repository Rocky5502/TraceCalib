import pytest

from scripts.prepare_context_replacement_candidate import (
    replacement_condition_row,
    replacement_run_id,
)


def test_replacement_run_id_preserves_source_identity() -> None:
    value = replacement_run_id(
        "study-qwen-agentless-retrieval-seed-1-pytest-6202",
        "pytest-dev__pytest-7982",
    )
    assert value.startswith("study-qwen-agentless-retrieval-seed-1-pytest-6202-")
    assert value.endswith("amendment-01-replacement-pytest-dev-pytest-7982")


def test_clean_replacement_does_not_require_stressor_manifest_row() -> None:
    row = replacement_condition_row(
        replacement_instance_id="pylint-dev__pylint-6528",
        replacement_problem_statement="clean issue",
        source_instance_id="pylint-dev__pylint-7080",
        condition="clean",
        source_condition=None,
    )

    assert row["replacement_condition"] == "clean"
    assert "retrieval_degradation" not in row


def test_retrieval_replacement_requires_source_parameters() -> None:
    with pytest.raises(ValueError, match="lacks retrieval degradation"):
        replacement_condition_row(
            replacement_instance_id="reserve__1",
            replacement_problem_statement="issue",
            source_instance_id="source__1",
            condition="retrieval_degradation",
            source_condition=None,
        )
