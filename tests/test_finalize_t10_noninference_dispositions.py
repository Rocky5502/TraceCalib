from __future__ import annotations

import pytest

from scripts.finalize_t10_noninference_dispositions import classify_guard_stop


def test_classify_guard_stop_requires_frozen_cap_evidence() -> None:
    record = {
        "status": "protocol_exclusion",
        "agentless_context_guard": {"technical_exclusion": True},
    }
    result = classify_guard_stop(record, [{"input_tokens": 13_446}])
    assert result["classification"] == "TECHNICAL_EXCLUSION_CONTEXT_CAP"
    assert result["replacement_executed"] is False

    with pytest.raises(ValueError, match="does not exceed"):
        classify_guard_stop(record, [{"input_tokens": 12_000}])


def test_classify_guard_stop_rejects_unmarked_record() -> None:
    with pytest.raises(ValueError, match="technical-exclusion marker"):
        classify_guard_stop(
            {"status": "protocol_exclusion", "agentless_context_guard": {}},
            [{"input_tokens": 13_446}],
        )
