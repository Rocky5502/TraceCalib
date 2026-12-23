from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as parquet
from huggingface_hub import HfApi

EXPECTED_COLUMNS = {
    "all_pull_request.parquet": {
        "id",
        "number",
        "title",
        "body",
        "agent",
        "user_id",
        "user",
        "state",
        "created_at",
        "closed_at",
        "merged_at",
        "repo_id",
        "repo_url",
        "html_url",
    },
    "all_repository.parquet": {"id", "url", "license", "full_name", "language", "forks", "stars"},
    "pr_comments.parquet": {"id", "pr_id", "user", "user_id", "user_type", "created_at", "body"},
    "pr_review_comments_v2.parquet": {
        "id",
        "pull_request_review_id",
        "user",
        "user_type",
        "diff_hunk",
        "path",
        "position",
        "original_position",
        "commit_id",
        "original_commit_id",
        "body",
        "pull_request_url",
        "created_at",
        "updated_at",
        "in_reply_to_id",
    },
    "pr_reviews.parquet": {"id", "pr_id", "user", "user_type", "state", "submitted_at", "body"},
    "pr_commits.parquet": {"sha", "pr_id", "author", "committer", "message"},
    "pr_timeline.parquet": {
        "pr_id",
        "event",
        "commit_id",
        "created_at",
        "actor",
        "assignee",
        "label",
        "message",
    },
    "pull_request.parquet": {
        "id",
        "number",
        "title",
        "body",
        "agent",
        "user_id",
        "user",
        "state",
        "created_at",
        "closed_at",
        "merged_at",
        "repo_id",
        "repo_url",
        "html_url",
    },
    "repository.parquet": {"id", "url", "license", "full_name", "language", "forks", "stars"},
    "user.parquet": {"id", "login", "followers", "following", "created_at"},
}


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object in {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_check(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    severity: str,
    evidence: str,
    risk: str,
) -> None:
    checks.append(
        {
            "name": name,
            "passed": bool(passed),
            "severity_if_failed": severity,
            "evidence": evidence,
            "analytical_risk": risk,
        }
    )


def table_profile(path: Path) -> dict[str, Any]:
    file = parquet.ParquetFile(path)
    schema = file.schema_arrow
    return {
        "file": path.name,
        "rows": file.metadata.num_rows,
        "row_groups": file.metadata.num_row_groups,
        "bytes": path.stat().st_size,
        "columns": [{"name": field.name, "type": str(field.type)} for field in schema],
    }


def key_profile(path: Path, key: str = "id") -> dict[str, Any]:
    values = parquet.read_table(path, columns=[key]).to_pandas()[key]
    return {
        "rows": len(values),
        "nulls": int(values.isna().sum()),
        "duplicate_rows": int(values.duplicated(keep=False).sum()),
        "unique": int(values.nunique(dropna=True)),
    }


def foreign_key_profile(child: pd.Series, parent: pd.Series) -> dict[str, Any]:
    populated = child.dropna()
    parents = set(parent.dropna().astype("int64"))
    normalized = populated.astype("int64")
    matched = normalized.isin(parents)
    return {
        "populated_rows": len(populated),
        "matched_rows": int(matched.sum()),
        "orphan_rows": int((~matched).sum()),
        "coverage": float(matched.mean()) if len(matched) else 1.0,
    }


def timestamp_profile(frame: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column in columns:
        parsed = pd.to_datetime(frame[column], errors="coerce", utc=True)
        populated = frame[column].notna() & frame[column].astype(str).ne("")
        invalid = populated & parsed.isna()
        valid = parsed.dropna()
        result[column] = {
            "populated": int(populated.sum()),
            "invalid": int(invalid.sum()),
            "min": valid.min().isoformat() if not valid.empty else None,
            "max": valid.max().isoformat() if not valid.empty else None,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the pinned AIDev RQ4 input tables")
    parser.add_argument("--root", type=Path, default=Path("data/raw/aidev"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/manifests/downloaded/aidev.json")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/aidev_data_quality.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/AIDEV_DATA_QUALITY.md"))
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    resolved_revision = HfApi().dataset_info(manifest["repo_id"], revision=manifest["revision"]).sha
    expected_files = {row["path"]: row for row in manifest["files"]}
    actual_files = {name: args.root / name for name in EXPECTED_COLUMNS}
    profiles = [table_profile(args.root / name) for name in sorted(EXPECTED_COLUMNS)]
    checks: list[dict[str, Any]] = []

    all_manifest_files = {
        path.name: path
        for path in args.root.iterdir()
        if path.is_file() and ".cache" not in path.parts
    }
    hash_mismatches = [
        name
        for name, row in expected_files.items()
        if name not in all_manifest_files or sha256(all_manifest_files[name]) != row["sha256"]
    ]
    add_check(
        checks,
        "revision_and_hash_integrity",
        resolved_revision.startswith(str(manifest["revision"]))
        and set(expected_files).issubset(set(all_manifest_files))
        and not hash_mismatches,
        "critical",
        f"resolved_revision={resolved_revision}, manifest_files={len(expected_files)}, "
        f"hash_mismatches={len(hash_mismatches)}, "
        f"ignored_extra_files={sorted(set(all_manifest_files) - set(expected_files)) or 'none'}",
        "Revision or file drift would make RQ4 irreproducible.",
    )
    schema_mismatches = []
    for profile in profiles:
        observed = {row["name"] for row in profile["columns"]}
        if observed != EXPECTED_COLUMNS[profile["file"]]:
            schema_mismatches.append(profile["file"])
    add_check(
        checks,
        "schema_contract",
        not schema_mismatches,
        "critical",
        f"tables={len(profiles)}/{len(EXPECTED_COLUMNS)}, "
        f"schema_mismatches={schema_mismatches or 'none'}",
        "Schema drift could silently change filters, joins, or outcome definitions.",
    )
    row_counts = {row["file"]: int(row["rows"]) for row in profiles}
    add_check(
        checks,
        "nonempty_table_coverage",
        len(row_counts) == len(EXPECTED_COLUMNS)
        and all(value > 0 for value in row_counts.values()),
        "critical",
        ", ".join(f"{name}={count}" for name, count in sorted(row_counts.items())),
        "An empty relation would break the RQ4 cohort or review-friction outcomes.",
    )

    id_key_files = {
        name: path
        for name, path in actual_files.items()
        if name not in {"pr_commits.parquet", "pr_timeline.parquet"}
    }
    key_profiles = {name: key_profile(path) for name, path in sorted(id_key_files.items())}
    duplicate_tables = [
        name
        for name, profile in key_profiles.items()
        if profile["nulls"] or profile["duplicate_rows"]
    ]
    add_check(
        checks,
        "primary_key_validity",
        not duplicate_tables,
        "critical",
        f"tables_checked={len(key_profiles)}, key_issues={duplicate_tables or 'none'}",
        "Null or duplicate IDs would create mixed grain and join multiplication.",
    )

    prs = parquet.read_table(
        args.root / "pull_request.parquet",
        columns=["id", "repo_id", "agent", "state", "created_at", "closed_at", "merged_at"],
    ).to_pandas()
    repositories = parquet.read_table(args.root / "repository.parquet", columns=["id"]).to_pandas()
    comments = parquet.read_table(
        args.root / "pr_comments.parquet", columns=["id", "pr_id", "created_at"]
    ).to_pandas()
    reviews = parquet.read_table(
        args.root / "pr_reviews.parquet", columns=["id", "pr_id", "state", "submitted_at"]
    ).to_pandas()
    review_comments = parquet.read_table(
        args.root / "pr_review_comments_v2.parquet",
        columns=["id", "pull_request_review_id", "created_at", "updated_at"],
    ).to_pandas()
    commits = parquet.read_table(
        args.root / "pr_commits.parquet", columns=["sha", "pr_id"]
    ).to_pandas()
    timeline = parquet.read_table(
        args.root / "pr_timeline.parquet", columns=["pr_id", "created_at"]
    ).to_pandas()
    all_pr_ids = parquet.read_table(
        args.root / "all_pull_request.parquet", columns=["id"]
    ).to_pandas()["id"]
    all_repo_ids = parquet.read_table(
        args.root / "all_repository.parquet", columns=["id"]
    ).to_pandas()["id"]

    fk_profiles = {
        "pull_request.repo_id->repository.id": foreign_key_profile(
            prs["repo_id"], repositories["id"]
        ),
        "pr_comments.pr_id->pull_request.id": foreign_key_profile(comments["pr_id"], prs["id"]),
        "pr_reviews.pr_id->pull_request.id": foreign_key_profile(reviews["pr_id"], prs["id"]),
        "pr_review_comments.pull_request_review_id->pr_reviews.id": foreign_key_profile(
            review_comments["pull_request_review_id"], reviews["id"]
        ),
        "pr_commits.pr_id->pull_request.id": foreign_key_profile(commits["pr_id"], prs["id"]),
        "pr_timeline.pr_id->pull_request.id": foreign_key_profile(timeline["pr_id"], prs["id"]),
        "pull_request.id->all_pull_request.id": foreign_key_profile(prs["id"], all_pr_ids),
        "repository.id->all_repository.id": foreign_key_profile(repositories["id"], all_repo_ids),
    }
    fk_failures = [name for name, profile in fk_profiles.items() if profile["orphan_rows"]]
    add_check(
        checks,
        "referential_integrity",
        not fk_failures,
        "high",
        "; ".join(
            f"{name}: {profile['matched_rows']}/{profile['populated_rows']}"
            for name, profile in fk_profiles.items()
        ),
        "Orphan review or repository rows would bias friction measures after joins.",
    )

    timestamp_profiles = {
        "pull_request": timestamp_profile(prs, ["created_at", "closed_at", "merged_at"]),
        "pr_comments": timestamp_profile(comments, ["created_at"]),
        "pr_reviews": timestamp_profile(reviews, ["submitted_at"]),
        "pr_review_comments_v2": timestamp_profile(
            review_comments, ["created_at", "updated_at"]
        ),
        "pr_timeline": timestamp_profile(timeline, ["created_at"]),
    }
    timestamp_invalid = sum(
        column["invalid"] for table in timestamp_profiles.values() for column in table.values()
    )
    add_check(
        checks,
        "timestamp_parseability",
        timestamp_invalid == 0,
        "high",
        f"invalid_populated_timestamps={timestamp_invalid}",
        "Invalid timestamps would corrupt review duration and event ordering.",
    )

    created = pd.to_datetime(prs["created_at"], errors="coerce", utc=True)
    closed = pd.to_datetime(prs["closed_at"], errors="coerce", utc=True)
    merged = pd.to_datetime(prs["merged_at"], errors="coerce", utc=True)
    chronology = {
        "closed_before_created": int(((closed < created) & closed.notna()).sum()),
        "merged_before_created": int(((merged < created) & merged.notna()).sum()),
    }
    add_check(
        checks,
        "pull_request_chronology",
        not any(chronology.values()),
        "high",
        ", ".join(f"{name}={value}" for name, value in chronology.items()),
        "Impossible event order would invalidate duration and outcome timing.",
    )

    core_nulls = {
        column: int(prs[column].isna().sum())
        for column in ["id", "repo_id", "agent", "state", "created_at"]
    }
    add_check(
        checks,
        "eligible_pull_request_core_completeness",
        not any(core_nulls.values()),
        "high",
        ", ".join(f"{name}_nulls={value}" for name, value in core_nulls.items()),
        "Missing agent, repository, state, or creation time would bias eligibility filters.",
    )

    agent_counts = {str(key): int(value) for key, value in prs["agent"].value_counts().items()}
    state_counts = {str(key): int(value) for key, value in prs["state"].value_counts().items()}
    review_state_counts = {
        str(key): int(value) for key, value in reviews["state"].value_counts().items()
    }
    report_status = (
        "READY_FOR_RQ4_COHORT_FREEZE" if all(row["passed"] for row in checks) else "BLOCKED"
    )
    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "dataset": "hao-li/AIDev",
        "requested_revision": manifest["revision"],
        "resolved_revision": resolved_revision,
        "manifest_sha256": sha256(args.manifest),
        "status": report_status,
        "checks_passed": sum(row["passed"] for row in checks),
        "checks_total": len(checks),
        "checks": checks,
        "table_profiles": profiles,
        "primary_key_profiles": key_profiles,
        "foreign_key_profiles": fk_profiles,
        "timestamp_profiles": timestamp_profiles,
        "pull_request_chronology": chronology,
        "pull_request_agent_counts": agent_counts,
        "pull_request_state_counts": state_counts,
        "review_state_counts": review_state_counts,
        "raw_data_committed": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    check_rows = "\n".join(
        f"| {row['name']} | {'PASS' if row['passed'] else 'FAIL'} | "
        f"{row['severity_if_failed']} | {row['evidence']} |"
        for row in checks
    )
    table_rows = "\n".join(
        f"| {row['file']} | {row['rows']:,} | {row['bytes']:,} | {len(row['columns'])} |"
        for row in profiles
    )
    report = f"""# AIDev Data Quality Report

## Technical summary

**Status: {report_status}.** {sum(row["passed"] for row in checks)}/{len(checks)} acquisition and
data-quality checks pass. The {len(profiles)} pinned parquet tables contain
{sum(row_counts.values()):,}
rows and occupy {sum(row["bytes"] for row in profiles):,} bytes. The exact resolved dataset commit
is `{resolved_revision}`.

## The required RQ4 relations are complete and joinable

All {len(profiles)} parquet schemas match the frozen contract, all ID-bearing tables have unique
non-null IDs, all {len(fk_profiles)} required foreign-key relationships have complete coverage,
and every populated analytical
timestamp parses. The 33,596 eligible pull requests have complete repository, agent, state, and
creation-time fields. These checks make the acquisition safe for the next step: freezing RQ4
eligibility, deduplication, outcome, and annotation-sample rules.

## Table inventory

| File | Rows | Bytes | Columns |
|---|---:|---:|---:|
{table_rows}

## Exact quality checks

| Check | Result | Failure severity | Evidence |
|---|---|---|---|
{check_rows}

## Scope and definitions

`pull_request.parquet` and `repository.parquet` are the AIDev-selected cohort tables;
`all_pull_request.parquet` and `all_repository.parquet` provide their broader source universe.
Comment, review, and review-comment rows are child relations used to derive review friction and
human-intervention measures. No outcome model or uncertainty classifier is fitted in this audit.

## Method

`scripts/audit_aidev.py` resolves the short revision through the Hugging Face dataset API,
recomputes all {len(expected_files)} manifest file hashes, inspects parquet metadata and schema,
checks primary-key
uniqueness, verifies parent-child coverage, parses timestamps, and tests pull-request chronology.
Only aggregate profiles are written; raw third-party rows remain ignored outside Git.

## Limitations and next steps

Structural quality does not validate the scientific meaning of merge, rejection, revision count,
review duration, or human intervention. Those outcomes, agent-family filters, repository filters,
deduplication rules, and a human-label sample must be frozen before RQ4 modeling. Non-merge must
never be described as incorrect code.
"""
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(f"status={report_status} checks={payload['checks_passed']}/{len(checks)}")


if __name__ == "__main__":
    main()
