"""Capture public profile evidence for the next high-confidence Actor batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.parse
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUTOMATION_TERMS = (
    r"\b(?:automated (?:service )?account|service account|machine account|"
    r"ci service|bot account)\b"
)
AUTOMATION_PATTERN = re.compile(AUTOMATION_TERMS, re.IGNORECASE)
BOT_NAME_PATTERN = re.compile(r"(?:^|[-_\s])bot(?:$|[-_\s])", re.IGNORECASE)
SERVICE_IDENTITY_PATTERN = re.compile(
    r"\b(?:engineering|build|documentation|docs?)\s+service(?:\s+\d+)?\b",
    re.IGNORECASE,
)
ORGANIZATION_NAME_PATTERN = re.compile(
    r"\b(?:platform|project|foundation|community|organization|organisation|team|labs?|inc\.?|llc|ltd\.?)\b",
    re.IGNORECASE,
)
PROFILE_FIELDS = (
    "login",
    "name",
    "bio",
    "company",
    "location",
    "blog",
    "twitter_username",
    "html_url",
)
PERSISTENT_AMBIGUITY_REASONS = {
    "generic_alias_does_not_directly_establish_a_person",
    "service_profile_requires_individual_review_not_high_confidence_human",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prior_identity_ambiguities(output_dir: Path) -> dict[str, str]:
    ambiguities: dict[str, str] = {}
    for path in sorted(output_dir.glob("queued_actor_batch_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for item in payload.get("withheld", []):
            reason = str(item.get("reason", ""))
            if reason in PERSISTENT_AMBIGUITY_REASONS:
                ambiguities[str(item.get("case_id", ""))] = reason
    return ambiguities


def _cache_key(account: str) -> str:
    return hashlib.sha256(account.casefold().encode()).hexdigest()


def _cached_profile(cache_dir: Path, account: str) -> dict[str, Any] | None:
    path = cache_dir / f"{_cache_key(account)}.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    profile = value.get("profile") if isinstance(value, dict) else None
    return profile if isinstance(profile, dict) else None


def _write_cached_profile(cache_dir: Path, account: str, profile: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    filtered = {field: profile.get(field) for field in PROFILE_FIELDS}
    payload = {
        "schema_version": 1,
        "account_requested": account,
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "source": "authenticated_gh_api",
        "profile": filtered,
    }
    path = cache_dir / f"{_cache_key(account)}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _gh_profile(account: str) -> dict[str, Any]:
    endpoint = f"users/{urllib.parse.quote(account, safe='')}"
    result = subprocess.run(
        [
            "gh",
            "api",
            "--header",
            "Accept: application/vnd.github+json",
            "--header",
            "X-GitHub-Api-Version: 2022-11-28",
            endpoint,
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if result.returncode != 0:
        # Do not copy gh stderr into artifacts: it may contain unrelated local context.
        raise RuntimeError(f"gh_api_exit_{result.returncode}")
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("GitHub profile response is not an object")
    return value


def _get_profile(
    account: str,
    cache_dir: Path,
    *,
    fetch: Callable[[str], dict[str, Any]] = _gh_profile,
    retries: int = 3,
) -> tuple[dict[str, Any], str]:
    cached = _cached_profile(cache_dir, account)
    if cached is not None:
        return cached, "cache"
    for attempt in range(retries):
        try:
            profile = fetch(account)
            _write_cached_profile(cache_dir, account, profile)
            return profile, "authenticated_gh_api"
        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError):
            if attempt + 1 >= retries:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _classify(profile: dict[str, Any]) -> tuple[str, str] | None:
    name = str(profile.get("name") or "").strip()
    bio = str(profile.get("bio") or "").strip()
    company = str(profile.get("company") or "").strip()
    location = str(profile.get("location") or "").strip()
    blog = str(profile.get("blog") or "").strip()
    twitter = str(profile.get("twitter_username") or "").strip()
    combined = " ".join((name, bio, company))
    if (
        AUTOMATION_PATTERN.search(combined)
        or BOT_NAME_PATTERN.search(name)
        or SERVICE_IDENTITY_PATTERN.search(" ".join((name, bio)))
    ):
        return (
            "automation/agent",
            "The public profile explicitly identifies automation, a bot, or a service account.",
        )
    if ORGANIZATION_NAME_PATTERN.search(name):
        return None
    personal_name = len([part for part in re.split(r"\s+", name) if part]) >= 2
    corroborators = [value for value in (bio, company, location, blog, twitter) if value]
    if personal_name and corroborators:
        return (
            "human",
            "A personal display name plus professional, location, site, social, or "
            "first-person biography evidence directly identifies an individual.",
        )
    return None


def _profile_summary(profile: dict[str, Any]) -> str:
    fields = []
    for label, key in (
        ("name", "name"),
        ("bio", "bio"),
        ("company", "company"),
        ("location", "location"),
        ("website", "blog"),
        ("social", "twitter_username"),
    ):
        value = str(profile.get(key) or "").strip()
        if value:
            fields.append(f"{label}={value}")
    return "; ".join(fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--max-requests", type=int, default=50)
    parser.add_argument("--request-delay-seconds", type=float, default=0.20)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(".codex_tmp/unreviewed_actor_rows.json"),
    )
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 40:
        raise ValueError("--limit must be between 1 and 40")
    if args.max_requests < args.limit:
        raise ValueError("--max-requests must be at least --limit")
    source_path = ROOT / args.input
    output_dir = ROOT / "artifacts/private/rq4_assistance"
    cache_dir = output_dir / "github_profile_cache"
    prior_ambiguities = _prior_identity_ambiguities(output_dir)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    observed = datetime.now(UTC)
    stamp = observed.strftime("%Y-%m-%dT%H-%M-%SZ")
    cases: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    attempts = 0
    cache_hits = 0
    network_requests = 0
    seen_accounts: set[str] = set()
    for row in source["rows"]:
        if len(cases) >= args.limit or attempts >= args.max_requests:
            break
        account = str(row["account"])
        if row["case_id"] in prior_ambiguities:
            withheld.append(
                {
                    "case_id": row["case_id"],
                    "account": account,
                    "reason": prior_ambiguities[row["case_id"]],
                    "profile_evidence": "retained in the separate ambiguity queue",
                }
            )
            continue
        normalized_account = account.casefold()
        if normalized_account in seen_accounts:
            withheld.append(
                {"case_id": row["case_id"], "account": account, "reason": "duplicate_account"}
            )
            continue
        seen_accounts.add(normalized_account)
        attempts += 1
        try:
            profile, evidence_source = _get_profile(account, cache_dir)
        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            withheld.append(
                {
                    "case_id": row["case_id"],
                    "account": account,
                    "reason": "profile_retrieval_failed_after_backoff",
                    "error_type": type(exc).__name__,
                }
            )
            continue
        if evidence_source == "cache":
            cache_hits += 1
        else:
            network_requests += 1
        decision = _classify(profile)
        if decision is None:
            withheld.append(
                {
                    "case_id": row["case_id"],
                    "account": account,
                    "reason": "public_profile_not_direct_enough_for_high_confidence",
                    "profile_evidence": _profile_summary(profile),
                }
            )
            if evidence_source != "cache":
                time.sleep(args.request_delay_seconds)
            continue
        recommendation, rationale = decision
        evidence_id = f"PROFILE-{row['case_id']}-{observed.strftime('%Y%m%dT%H%M%SZ')}"
        cases.append(
            {
                "case_id": row["case_id"],
                "account": account,
                "ai_recommendation": recommendation,
                "ai_confidence": "HIGH",
                "evidence_ids": [evidence_id],
                "evidence_source": evidence_source,
                "profile_url": str(profile.get("html_url") or row["profile_url"]),
                "profile_evidence": _profile_summary(profile),
                "rationale": rationale,
                "ambiguity": "none",
            }
        )
        if evidence_source != "cache":
            time.sleep(args.request_delay_seconds)
    payload = {
        "schema_version": 1,
        "case_type": "actor_review_batch",
        "status": "READY_FOR_HUMAN_APPROVAL",
        "prepared_at_utc": observed.isoformat(),
        "selection_rule": (
            "HIGH confidence only from captured direct public-profile evidence. "
            "GitHub user_type and username alone are not used."
        ),
        "official_human_fields_written": False,
        "case_count": len(cases),
        "source_unreviewed_rows_sha256": _sha256(source_path),
        "requests_attempted": attempts,
        "cache_hits": cache_hits,
        "authenticated_network_requests": network_requests,
        "retrieval_concurrency": 1,
        "backoff_seconds": [1, 2],
        "cases": cases,
        "withheld": withheld,
        "allowed_responses": [
            "APPROVE ACTOR ALL",
            "EDIT ACTOR <case ID>",
            "SHOW MORE ACTOR <case ID>",
        ],
    }
    output = output_dir / f"queued_actor_batch_{stamp}.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": payload["status"],
                "case_count": len(cases),
                "output": str(output.relative_to(ROOT)).replace("\\", "/"),
            }
        )
    )


if __name__ == "__main__":
    main()
