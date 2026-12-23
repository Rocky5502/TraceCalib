from __future__ import annotations

from scripts.validate_agentless_context_screen import _cap_feasible, _old_proxy_feasible


def test_observed_old_proxy_can_miss_unselected_large_file() -> None:
    lengths = {
        "file_localization_tokens": 1_000,
        "min_joint_primary_context_tokens": 4_000,
        "probe_envelope_tokens": 2_000,
        "max_all_selectable_single_file_localization_tokens": 20_000,
        "max_all_selectable_single_file_repair_tokens": 18_000,
    }
    assert _old_proxy_feasible(lengths) is True
    assert _cap_feasible(lengths, 12_000) is False
    assert _cap_feasible(lengths, 24_000) is True


def test_32k_request_respects_deployment_reservations() -> None:
    lengths = {
        "file_localization_tokens": 1_000,
        "min_joint_primary_context_tokens": 1_000,
        "probe_envelope_tokens": 2_000,
        "max_all_selectable_single_file_localization_tokens": 29_695,
        "max_all_selectable_single_file_repair_tokens": 29_695,
    }
    assert _cap_feasible(lengths, 32_000) is True
    lengths["max_all_selectable_single_file_repair_tokens"] = 29_696
    assert _cap_feasible(lengths, 32_000) is False
