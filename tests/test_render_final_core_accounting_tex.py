from scripts.render_final_core_accounting_tex import render


def test_render_reconciled_accounting() -> None:
    payload = {
        "status": "FINAL_RECONCILED",
        "planned_positions": 1440,
        "dispositions": {
            "accepted_valid": 966,
            "governed_technical_exclusion": 43,
            "infrastructure_invalid_unresolved": 0,
            "partial_or_aborted_unresolved": 0,
            "not_required_after_population_stopping_rule": 431,
        },
        "accepted_valid_detail": {"resolved_success": 50, "valid_agent_failure": 916},
    }
    text = render(payload, "abc")
    assert "966" in text
    assert "43" in text
    assert "431" in text
    assert "0/12" not in text
