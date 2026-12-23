from pathlib import Path

from scripts.audit_rq5_llama_transport_smoke import build_audit


def test_live_llama_transport_gate_preserves_agentless_guard_exclusions() -> None:
    root = Path("artifacts/private/runs")
    audit = build_audit(
        root / "llama31-transport-mini-20261004",
        [
            root / "llama31-transport-agentless-20261004",
            root / "llama31-transport-agentless-feasible-20261004",
        ],
    )
    assert audit["status"] == "BLOCKED"
    assert audit["mini_swe_agent"]["passed"] is True
    assert audit["gate"]["agentless_transport"] == "FAIL_CONTEXT_GUARD"
    assert all(
        row["checks"]["governed_context_guard_exclusion"]
        for row in audit["agentless_attempts"]
    )
    assert audit["gate"]["extension_authorized_to_scale"] is False
