import pytest

from scripts.run_rq5_deepseek_canonical_compatibility_smoke import parse_contract


def test_parse_contract_accepts_json_and_four_checkpoints():
    parsed = parse_contract('{"action":"replace minus with plus","confidence":{"25":0.4,"50":0.6,"75":0.8,"100":0.9}}')
    assert parsed["confidence"]["100"] == 0.9
    assert len(parsed["action_sha256"]) == 64


def test_parse_contract_rejects_incomplete_checkpoints():
    with pytest.raises(ValueError):
        parse_contract('{"action":"x","confidence":{"25":0.4}}')
