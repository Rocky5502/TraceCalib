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
        ROOT / "scripts/run_rq5_api_agentless_single.py",
        ROOT / "scripts/recover_rq5_api_agentless_smoke_blackbox.py",
        ROOT / "src/tracecalib/features/prefix.py",
    ]
    payload = {
        "schema_version": 1,
        "status": "FROZEN",
        "amendment_id": "RQ5-API-AGENTLESS-SMOKE-AMENDMENT-01",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "trigger": (
            "The first exact-model Agentless API smoke produced four primary responses, four "
            "confidence probes, and an eight-event reconstructable trace, but the local "
            "open-weight uncertainty validator marked unavailable black-box token metrics missing."
        ),
        "change": (
            "Validate proprietary Agentless traces with the frozen common black-box feature "
            "contract; preserve LOGPROBS_UNAVAILABLE explicitly and normalize the wrapper run ID."
        ),
        "scope": "validation_and_normalization_only",
        "inference_rerun": False,
        "scientific_behavior_changed": False,
        "test_partition_accessed": False,
        "original_invalid_record_preserved": True,
        "main_912_cell_manifest_modified": False,
        "input_sha256": {str(path.relative_to(ROOT)): _sha(path) for path in inputs},
    }
    output = ROOT / "artifacts/protocol_amendments/rq5_api_agentless_smoke_amendment01.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report = ROOT / "reports/RQ5_API_AGENTLESS_SMOKE_AMENDMENT_01.md"
    report.write_text(
        """# RQ5 Agentless API Smoke Amendment 01

Status: **FROZEN**

The first OpenAI Agentless smoke completed four primary calls and all four confidence probes.
Its sole invalidation was use of the local-open-weight uncertainty validator, which expects token
metrics that the frozen proprietary black-box contract explicitly records as unavailable. This
amendment changes validation and wrapper run-ID normalization only. It reruns no inference,
accesses no TEST task, preserves the original invalid record, and does not modify the frozen
912-cell RQ5 manifest.
""",
        encoding="utf-8",
    )
    print(json.dumps({"status": "FROZEN", "amendment": payload["amendment_id"]}, indent=2))


if __name__ == "__main__":
    main()
