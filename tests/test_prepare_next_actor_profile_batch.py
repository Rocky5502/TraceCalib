from __future__ import annotations

import json
from pathlib import Path

from scripts.prepare_next_actor_profile_batch import (
    _classify,
    _get_profile,
    _prior_identity_ambiguities,
)


def test_actor_classification_requires_direct_evidence() -> None:
    assert _classify({"login": "person", "type": "User"}) is None
    assert _classify({"name": "Ada Lovelace", "company": "Analytical Engines"}) == (
        "human",
        "A personal display name plus professional, location, site, social, or "
        "first-person biography evidence directly identifies an individual.",
    )
    assert _classify({"name": "Release Bot", "bio": "Automated service account"}) == (
        "automation/agent",
        "The public profile explicitly identifies automation, a bot, or a service account.",
    )
    assert _classify(
        {
            "name": "VS MobileTools Engineering Service 2",
            "bio": "VS MobileTools Engineering Service 2",
            "location": "Redmond, WA",
        }
    ) == (
        "automation/agent",
        "The public profile explicitly identifies automation, a bot, or a service account.",
    )
    assert _classify(
        {
            "name": "Ada Lovelace",
            "bio": "Software engineer working on service reliability",
            "company": "Analytical Engines",
        }
    ) == (
        "human",
        "A personal display name plus professional, location, site, social, or "
        "first-person biography evidence directly identifies an individual.",
    )
    assert _classify(
        {
            "name": "Sebastian Gräf",
            "bio": "DevOps isn't about automation, just as astronomy isn't about telescopes.",
            "company": "graef.io",
        }
    ) == (
        "human",
        "A personal display name plus professional, location, site, social, or "
        "first-person biography evidence directly identifies an individual.",
    )
    assert _classify({"name": "Parse Platform", "company": "@parse-community"}) is None


def test_profile_cache_avoids_duplicate_network_request(tmp_path: Path) -> None:
    calls = 0

    def fetch(account: str) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"login": account, "name": "Ada Lovelace", "location": "London"}

    first, first_source = _get_profile("ada", tmp_path, fetch=fetch)
    second, second_source = _get_profile("ADA", tmp_path, fetch=fetch)

    assert calls == 1
    assert first_source == "authenticated_gh_api"
    assert second_source == "cache"
    assert second["login"] == first["login"]
    assert second["name"] == first["name"]
    assert second["location"] == first["location"]
    cache_payload = json.loads(next(tmp_path.iterdir()).read_text(encoding="utf-8"))
    assert "type" not in cache_payload["profile"]


def test_prior_explicit_identity_ambiguity_remains_separate(tmp_path: Path) -> None:
    (tmp_path / "queued_actor_batch_1.json").write_text(
        json.dumps(
            {
                "withheld": [
                    {
                        "case_id": "ACTOR-0007",
                        "reason": "generic_alias_does_not_directly_establish_a_person",
                    },
                    {
                        "case_id": "ACTOR-0009",
                        "reason": "public_profile_not_direct_enough_for_high_confidence",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    assert _prior_identity_ambiguities(tmp_path) == {
        "ACTOR-0007": "generic_alias_does_not_directly_establish_a_person"
    }
