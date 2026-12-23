from scripts.audit_pre_test_pipeline_preparation import audit


def test_pre_test_pipeline_preparation_is_ready_and_sealed() -> None:
    result = audit()

    assert result["status"] == "READY_AWAITING_TRAIN_CAL_POPULATION"
    assert result["checks_passed"] == result["checks_total"]
    assert result["test_outcomes_opened"] is False
    assert result["rq1"]["method_count"] == 7
    assert result["rq3"]["policy_count"] == 9
    assert "PRE_TEST_FREEZE_AUDIT PASS" in result["data_dependent_pending"]
