import json
from pathlib import Path


def test_canonical_endpoint_derivative_changes_only_deepseek_identity():
    parent = json.loads(Path("artifacts/frozen/rq5_api_main_protocol.deepseek-thinking-disabled.v1.json").read_text())
    child = json.loads(Path("artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.v1.json").read_text())
    amendment = json.loads(Path("artifacts/protocol_amendments/rq5-api-deepseek-canonical-endpoint.v1.json").read_text())
    assert amendment["status"] == "FROZEN_AUTHORIZED_PROSPECTIVE_COMPATIBILITY_SMOKE_REQUIRED"
    assert child["total_cells"] == parent["total_cells"] == 912
    assert child["tasks"] == parent["tasks"]
    assert child["primary_design"] == parent["primary_design"]
    assert child["robustness_design"] == parent["robustness_design"]
    assert child["request_contract"] == parent["request_contract"]
    assert child["models"] | {"deepseek": "deepseek-v4-flash"} == parent["models"]
    assert sum(row["family"] == "deepseek" and row["model_id"] == "deepseek-flash" for row in child["cells"]) == 228
    assert all(row["model_id"] == p["model_id"] for row, p in zip(child["cells"], parent["cells"]) if row["family"] != "deepseek")
    assert child["main_execution_authorized"] is False
    assert child["test_partition_accessed_during_amendment"] is False


def test_smoke_passed_derivative_preserves_cell_design():
    before = json.loads(Path("artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.v1.json").read_text())
    after = json.loads(Path("artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.smoke-passed.v1.json").read_text())
    audit = json.loads(Path("artifacts/analysis/rq5_api/deepseek_canonical_compatibility_audit.json").read_text())
    assert audit["status"] == "PASS"
    assert audit["sealed_test_accessed"] is False
    assert audit["main_cells_executed"] == 0
    assert after["cells"] == before["cells"]
    assert after["compatibility_smoke_status"] == "PASS"
    assert after["main_execution_authorized"] is False
