from scripts.freeze_protocol_amendment_01 import AMENDMENT_ID, FAILED_RUN_ID


def test_amendment_identity_is_stable() -> None:
    assert AMENDMENT_ID == "swebench-core-v1.5-amendment-01-context-feasibility"
    assert FAILED_RUN_ID.endswith("pytest-dev-pytest-6202")
