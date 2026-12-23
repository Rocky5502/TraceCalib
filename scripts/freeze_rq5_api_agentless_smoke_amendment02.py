from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    inputs = [
        ROOT / "artifacts/frozen/rq5_api_agentless_smoke_protocol.json",
        ROOT / "artifacts/protocol_amendments/rq5_api_agentless_smoke_amendment01.json",
        ROOT / "scripts/run_rq5_api_agentless_single.py",
    ]
    payload = {
        "schema_version": 1,
        "status": "FROZEN",
        "amendment_id": "RQ5-API-AGENTLESS-SMOKE-AMENDMENT-02",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "family": "deepseek",
        "failure_class": "provider_model_compatibility",
        "trigger": (
            "The first Agentless localization request returned HTTP 200 and the exact "
            "deepseek-v4-flash identity, consumed 1024 output tokens, ended for length, and "
            "yielded no parseable localization trajectory."
        ),
        "change": (
            "Increase only the DeepSeek Agentless output envelope from 1024 to 4096 tokens; "
            "the model, prompt, task, condition, temperature, agent, and selection are unchanged."
        ),
        "scope": "deepseek_agentless_api_requests",
        "failed_attempt_preserved": True,
        "rerun_authorized": "one_full_smoke_retry_after_frozen_compatibility_amendment",
        "scientific_behavior_changed": False,
        "test_partition_accessed": False,
        "main_912_cell_manifest_modified": False,
        "main_execution_requirement": (
            "Apply this frozen provider compatibility overlay to DeepSeek Agentless cells; "
            "do not mutate the 912-cell cell-selection manifest."
        ),
        "input_sha256": {str(path.relative_to(ROOT)): _sha(path) for path in inputs},
    }
    output = ROOT / "artifacts/protocol_amendments/rq5_api_agentless_smoke_amendment02.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report = ROOT / "reports/RQ5_API_AGENTLESS_SMOKE_AMENDMENT_02.md"
    report.write_text(
        """# RQ5 Agentless API Smoke Amendment 02

Status: **FROZEN**

The first DeepSeek Agentless localization call returned HTTP 200 with the exact model identity,
but exhausted the 1,024-token envelope (`finish_reason=length`) before emitting parseable
localization. The failed attempt remains preserved. One retry is authorized with a 4,096-token
output envelope, matching the already-frozen DeepSeek confidence-probe compatibility envelope.
No model, prompt, task, condition, temperature, selection, or TEST data changes. The frozen
912-cell manifest is not modified; this amendment is an explicit provider compatibility overlay.
""",
        encoding="utf-8",
    )
    print(json.dumps({"status": "FROZEN", "amendment": payload["amendment_id"]}, indent=2))


if __name__ == "__main__":
    main()
