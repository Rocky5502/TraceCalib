from scripts.audit_rq5_api_agent_smoke import _percentile


def test_percentile_is_deterministic_for_short_smoke_series() -> None:
    assert _percentile([1.0, 3.0, 2.0], 0.95) == 3.0
    assert _percentile([], 0.95) == 0.0
