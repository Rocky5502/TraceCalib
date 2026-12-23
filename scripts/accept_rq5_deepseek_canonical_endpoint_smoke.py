"""Freeze append-only acceptance of the canonical DeepSeek compatibility smoke."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.v1.json"
AMENDMENT = ROOT / "artifacts/protocol_amendments/rq5-api-deepseek-canonical-endpoint.v1.json"
AUDIT = ROOT / "artifacts/analysis/rq5_api/deepseek_canonical_compatibility_audit.json"
ACCEPTANCE = ROOT / "artifacts/protocol_amendments/rq5-api-deepseek-canonical-endpoint.v1.acceptance.json"
OUTPUT = ROOT / "artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.smoke-passed.v1.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for path in (ACCEPTANCE, OUTPUT):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("sealed_test_accessed") is not False or audit.get("main_cells_executed") != 0:
        raise ValueError("Canonical endpoint compatibility smoke did not pass the frozen gate")
    if not all(audit.get("acceptance", {}).values()):
        raise ValueError("One or more compatibility acceptance criteria failed")
    if len(audit.get("calls", [])) != 2 or {row["agent"] for row in audit["calls"]} != {"mini_swe_agent", "agentless"}:
        raise ValueError("Expected exactly the two frozen transport checks")
    now = datetime.now(UTC).isoformat()
    acceptance = {
        "schema_version": 1,
        "amendment_id": amendment["amendment_id"],
        "status": "FROZEN_COMPATIBILITY_PASS",
        "accepted_at_utc": now,
        "amendment_sha256": sha(AMENDMENT),
        "pre_smoke_protocol_sha256": sha(PARENT),
        "compatibility_audit_sha256": sha(AUDIT),
        "sealed_test_accessed": False,
        "main_cells_executed": 0,
        "scientific_design_changed_by_smoke": False,
        "next_state": "READY_AWAITING_EXPLICIT_MAIN_LAUNCH_AUTHORIZATION",
    }
    ACCEPTANCE.write_text(json.dumps(acceptance, indent=2) + "\n", encoding="utf-8")
    child = deepcopy(parent)
    child["protocol_id"] = "rq5-api-main-v2.2-deepseek-canonical-endpoint-smoke-passed"
    child["status"] = "FROZEN_READY_NOT_LAUNCHED_TEST_SEALED"
    child["frozen_at_utc"] = now
    child["parent_protocol"] = parent["protocol_id"]
    child["parent_protocol_sha256"] = sha(PARENT)
    child["compatibility_smoke_status"] = "PASS"
    child["compatibility_smoke_audit_sha256"] = sha(AUDIT)
    child["canonical_endpoint_acceptance_sha256"] = sha(ACCEPTANCE)
    child["main_execution_authorized"] = False
    child["test_partition_accessed_during_amendment"] = False
    OUTPUT.write_text(json.dumps(child, indent=2) + "\n", encoding="utf-8")
    OUTPUT.with_suffix(".json.sha256").write_text(f"{sha(OUTPUT)}  {OUTPUT.name}\n", encoding="utf-8")
    print(json.dumps({"status": child["status"], "protocol_sha256": sha(OUTPUT), "acceptance_sha256": sha(ACCEPTANCE)}))


if __name__ == "__main__":
    main()
