from __future__ import annotations

import pytest

from scripts.build_rq2_adjudication_packet import evidence_digest, priority_group


def test_priority_group_order() -> None:
    assert priority_group("other", "unclear_multi_causal") == 1
    assert priority_group("repair", "generation") == 2
    assert priority_group("execution", "retrieval") == 3
    assert priority_group("planning", "retrieval") == 4
    assert priority_group("execution", "repair") == 5
    assert priority_group("planning", "execution") == 6


def test_evidence_digest_requires_resolved_events() -> None:
    with pytest.raises(ValueError, match="do not resolve"):
        evidence_digest(["RQ2-PKT-0001-E001"], {})
