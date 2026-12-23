"""Create the approved DeepSeek-only RQ5 main-protocol derivative."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "artifacts/frozen/rq5_api_main_protocol.json"
AMENDMENT = ROOT / (
    "artifacts/protocol_amendments/"
    "rq5-api-deepseek-agentless-thinking-disabled.v1.json"
)
SMOKE_AUDIT = ROOT / "artifacts/analysis/rq5_api/agentless_smoke_audit.json"
OUTPUT = ROOT / (
    "artifacts/frozen/rq5_api_main_protocol.deepseek-thinking-disabled.v1.json"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    audit = json.loads(SMOKE_AUDIT.read_text(encoding="utf-8"))
    if amendment.get("status") != "FROZEN_APPROVED":
        raise ValueError("DeepSeek amendment is not approved and frozen")
    deepseek = next(row for row in audit["families"] if row["family"] == "deepseek")
    if not deepseek.get("passed") or deepseek.get("model") != parent["models"]["deepseek"]:
        raise ValueError("Amended DeepSeek Agentless smoke did not pass exact-model acceptance")
    payload = parent | {
        "protocol_id": "rq5-api-main-v2.1-deepseek-agentless-thinking-disabled",
        "status": "FROZEN_NOT_LAUNCHED_TEST_SEALED",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "parent_protocol": parent["protocol_id"],
        "parent_protocol_sha256": _sha(PARENT),
        "provider_specific_amendments": {
            "deepseek": {
                "agentless": amendment["request_body"],
                "mini_swe_agent": None,
                "model_id": amendment["frozen_model_id"],
                "amendment_id": amendment["amendment_id"],
                "amendment_sha256": _sha(AMENDMENT),
            }
        },
        "amendment_diff": [
            {
                "selector": {"family": "deepseek", "agent": "agentless"},
                "operation": "add_request_field",
                "path": "thinking.type",
                "value": "disabled",
            }
        ],
        "amended_smoke_audit_sha256": _sha(SMOKE_AUDIT),
        "test_partition_accessed_during_amendment": False,
        "main_execution_authorized": False,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUTPUT.with_suffix(".json.sha256").write_text(
        f"{_sha(OUTPUT)}  {OUTPUT.name}\n", encoding="utf-8"
    )
    print(json.dumps({"status": payload["status"], "sha256": _sha(OUTPUT)}))


if __name__ == "__main__":
    main()
