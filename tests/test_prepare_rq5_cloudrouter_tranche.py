from copy import deepcopy

import pytest

from scripts.prepare_rq5_cloudrouter_tranche import PARENT_TRANCHE, read, verify_selection
from scripts.rq5_cloudrouter_agent_wiring import SELECTION


def test_real_prospective_selection_has_all_four_families():
    selection, _ = read(SELECTION)
    original, _ = read(PARENT_TRANCHE)
    assert verify_selection(selection, original) == {
        "anthropic": "claude-sonnet-4-6",
        "deepseek": "deepseek-flash",
        "google": "gemini-3.8-flash",
        "openai": "gpt-5.6-terra",
    }


@pytest.mark.parametrize("changed", ["temperature", "duplicate_source", "path"])
def test_reject_drift_in_frozen_selection(changed):
    selection, _ = read(SELECTION)
    original, _ = read(PARENT_TRANCHE)
    candidate = deepcopy(selection)
    cell = candidate["cells"][0]
    if changed == "temperature":
        cell["temperature"] = 0.4
    elif changed == "duplicate_source":
        cell["source_cell_id"] = candidate["cells"][1]["source_cell_id"]
    else:
        cell["path"] = "/v1/messages"
    with pytest.raises(ValueError):
        verify_selection(candidate, original)
