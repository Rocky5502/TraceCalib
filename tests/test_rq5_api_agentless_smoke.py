from scripts.freeze_rq5_api_agentless_smoke import _canonical


def test_canonical_hash_is_key_order_independent() -> None:
    assert _canonical({"a": 1, "b": 2}) == _canonical({"b": 2, "a": 1})
