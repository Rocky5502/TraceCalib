from __future__ import annotations

import pytest

from scripts.build_agentless_feasibility_decision import recommended_option


def test_over_conservative_screen_recommends_secondary_coverage() -> None:
    assert recommended_option({"classification": "OVER_CONSERVATIVE"}) == "B"


def test_decision_requires_completed_validation() -> None:
    with pytest.raises(ValueError, match="completed screen validation"):
        recommended_option({"classification": "VALID"})
