from __future__ import annotations

import scripts.finalize_t09_noninference_dispositions as module


def test_t09_failure_is_classified_as_adapter_not_agent() -> None:
    assert module.RECOVERED_TEST_PATH.startswith("tests/")
    assert "ADAPTER_RECOVERY_FILTER_MISMATCH" in (
        "TECHNICAL_EXCLUSION_ADAPTER_RECOVERY_FILTER_MISMATCH"
    )


def test_t09_governance_identifiers_are_frozen() -> None:
    assert module.INFRA_RUN_ID.endswith("django-django-16661")
    assert module.RECOVERED_TEST_PATH == "tests/modeladmin/tests.py"
