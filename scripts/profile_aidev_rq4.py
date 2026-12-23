from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

DATASET_REVISION = "68ed5f4b80d27a9e057fc57567f38bd322ac73ec"
OBSERVATION_CUTOFF = pd.Timestamp("2025-08-01T23:59:59Z")
ANNOTATION_SEED = 4815
ANNOTATION_COUNTS = {"development": 24, "validation": 36}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def normalized_actor(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.casefold()


def non_author_user_events(events: pd.DataFrame, prs: pd.DataFrame) -> pd.DataFrame:
    joined = events.merge(
        prs[["id", "repo_id", "agent", "user", "created_at"]],
        left_on="pr_id",
        right_on="id",
        how="inner",
        suffixes=("_actor", "_author"),
        validate="many_to_one",
    )
    joined["candidate_non_author_user"] = (
        joined["user_type"].eq("User")
        & normalized_actor(joined["user_actor"]).ne("")
        & normalized_actor(joined["user_actor"]).ne(normalized_actor(joined["user_author"]))
    )
    return joined


def annotation_split(repo_id: int) -> str:
    value = hashlib.sha256(f"{ANNOTATION_SEED}:{repo_id}".encode()).hexdigest()
    return "development" if int(value[:8], 16) % 5 < 2 else "validation"


def deterministic_sample(frame: pd.DataFrame, n: int, label: str) -> pd.DataFrame:
    if len(frame) < n:
        raise ValueError(f"Insufficient {label} rows: requested {n}, found {len(frame)}")
    ranks = frame["id"].map(
        lambda value: hashlib.sha256(
            f"{ANNOTATION_SEED}:{label}:{int(value)}".encode()
        ).hexdigest()
    )
    return frame.assign(_rank=ranks).sort_values("_rank").head(n).drop(columns="_rank")


def timestamp_column(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_datetime(frame[column], errors="coerce", utc=True)


def count_dict(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().sort_index().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze and profile the AIDev RQ4 cohort contract")
    parser.add_argument("--root", type=Path, default=Path("data/raw/aidev"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/manifests/downloaded/aidev.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/frozen/aidev_rq4_cohort_profile.json")
    )
    parser.add_argument(
        "--sample-out",
        type=Path,
        default=Path("data/manifests/frozen/aidev_rq4_annotation_sample.json"),
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("resolved_revision") != DATASET_REVISION:
        raise ValueError("AIDev revision does not match the RQ4 contract")

    prs = pd.read_parquet(args.root / "pull_request.parquet")
    repositories = pd.read_parquet(args.root / "repository.parquet")
    comments = pd.read_parquet(args.root / "pr_comments.parquet")
    reviews = pd.read_parquet(args.root / "pr_reviews.parquet")
    inline_comments = pd.read_parquet(args.root / "pr_review_comments_v2.parquet")
    commits = pd.read_parquet(args.root / "pr_commits.parquet")
    timeline = pd.read_parquet(args.root / "pr_timeline.parquet")

    for column in ("created_at", "closed_at", "merged_at"):
        prs[column] = timestamp_column(prs, column)
    comments["created_at"] = timestamp_column(comments, "created_at")
    reviews["submitted_at"] = timestamp_column(reviews, "submitted_at")
    inline_comments["created_at"] = timestamp_column(inline_comments, "created_at")
    timeline["created_at"] = timestamp_column(timeline, "created_at")

    if prs["id"].duplicated().any() or repositories["id"].duplicated().any():
        raise ValueError("AIDev PR/repository IDs are not unique")
    if not prs["repo_id"].isin(repositories["id"]).all():
        raise ValueError("AIDev PR contains an unknown repository")
    if int(repositories["stars"].min()) <= 100:
        raise ValueError("AIDev-pop repository threshold is not strictly above 100 stars")

    review_events = non_author_user_events(reviews, prs)
    comment_events = non_author_user_events(comments, prs)
    review_to_pr = reviews.set_index("id")["pr_id"]
    inline_comments["pr_id"] = inline_comments["pull_request_review_id"].map(review_to_pr)
    if inline_comments["pr_id"].isna().any():
        raise ValueError("Corrected inline review comments contain unknown review IDs")
    inline_events = non_author_user_events(inline_comments, prs)
    review_candidates = review_events[review_events["candidate_non_author_user"]].copy()
    comment_candidates = comment_events[comment_events["candidate_non_author_user"]].copy()
    inline_candidates = inline_events[inline_events["candidate_non_author_user"]].copy()

    distinct_commits = commits.drop_duplicates(["pr_id", "sha"])
    commit_counts = distinct_commits.groupby("pr_id")["sha"].size()
    revision_observed = prs["id"].isin(commit_counts.index)
    additional_commits = prs["id"].map(commit_counts).sub(1).clip(lower=0)

    first_review = review_candidates.groupby("pr_id")["submitted_at"].min()
    first_comment = comment_candidates.groupby("pr_id")["created_at_actor"].min()
    first_inline = inline_candidates.groupby("pr_id")["created_at_actor"].min()
    event_times = pd.concat(
        [
            first_review.rename("event_time").to_frame(),
            first_comment.rename("event_time").to_frame(),
            first_inline.rename("event_time").to_frame(),
        ]
    )
    first_intervention = event_times.groupby(level=0)["event_time"].min()
    censor_time = prs["closed_at"].fillna(OBSERVATION_CUTOFF).clip(upper=OBSERVATION_CUTOFF)
    first_review_at = prs["id"].map(first_review)
    first_intervention_at = prs["id"].map(first_intervention)
    review_event_observed = first_review_at.notna() & first_review_at.le(censor_time)
    intervention_observed = first_intervention_at.notna() & first_intervention_at.le(censor_time)
    review_end = first_review_at.where(review_event_observed, censor_time)
    intervention_end = first_intervention_at.where(intervention_observed, censor_time)
    review_hours = (review_end - prs["created_at"]).dt.total_seconds().div(3600)
    intervention_hours = (intervention_end - prs["created_at"]).dt.total_seconds().div(3600)
    if (review_hours < 0).any() or (intervention_hours < 0).any():
        raise ValueError("Negative RQ4 event/censoring duration detected")

    changes_requested = review_candidates[review_candidates["state"].eq("CHANGES_REQUESTED")]
    merged = prs["merged_at"].notna()
    closed_unmerged = prs["closed_at"].notna() & ~merged
    open_at_cutoff = prs["closed_at"].isna()

    text_review_ids = set(
        review_candidates.loc[
            review_candidates["body"].fillna("").astype(str).str.strip().ne(""), "pr_id"
        ]
    )
    text_comment_ids = set(
        comment_candidates.loc[
            comment_candidates["body"].fillna("").astype(str).str.strip().ne(""), "pr_id"
        ]
    )
    text_inline_ids = set(
        inline_candidates.loc[
            inline_candidates["body"].fillna("").astype(str).str.strip().ne(""), "pr_id"
        ]
    )
    annotation_pool = prs[
        prs["id"].isin(text_review_ids | text_comment_ids | text_inline_ids)
    ][
        ["id", "repo_id", "agent"]
    ].copy()
    annotation_pool["split"] = annotation_pool["repo_id"].map(annotation_split)
    sampled_parts: list[pd.DataFrame] = []
    for agent in sorted(annotation_pool["agent"].unique()):
        for split, n in ANNOTATION_COUNTS.items():
            cell = annotation_pool[
                annotation_pool["agent"].eq(agent) & annotation_pool["split"].eq(split)
            ]
            sampled_parts.append(deterministic_sample(cell, n, f"{agent}:{split}"))
    sample = pd.concat(sampled_parts, ignore_index=True).sort_values(["split", "agent", "id"])
    development_repos = set(sample.loc[sample["split"].eq("development"), "repo_id"])
    validation_repos = set(sample.loc[sample["split"].eq("validation"), "repo_id"])
    if development_repos & validation_repos:
        raise ValueError("Annotation development and validation repositories overlap")

    now = datetime.now(UTC).isoformat()
    provenance = {
        "generated_at_utc": now,
        "git_commit": git_sha(),
        "dataset": "hao-li/AIDev",
        "dataset_revision": DATASET_REVISION,
        "download_manifest_sha256": sha256(args.manifest),
        "script": "scripts/profile_aidev_rq4.py",
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "COHORT_FROZEN_OUTCOMES_REQUIRE_ACTOR_VALIDATION",
        "provenance": provenance,
        "cohort": {
            "unit": "one unique AIDev-pop pull request",
            "rows": int(len(prs)),
            "repositories": int(prs["repo_id"].nunique()),
            "repository_filter": "AIDev-pop source table; repository.stars > 100",
            "minimum_repository_stars": int(repositories["stars"].min()),
            "created_at_min": prs["created_at"].min().isoformat(),
            "created_at_max": prs["created_at"].max().isoformat(),
            "observation_cutoff": OBSERVATION_CUTOFF.isoformat(),
            "agent_counts": count_dict(prs["agent"]),
            "deduplication": "pull_request.id; duplicate rows are fatal",
        },
        "outcomes": {
            "merged": {
                "definition": "merged_at is populated",
                "numerator": int(merged.sum()),
                "denominator": int(len(prs)),
                "status": "ready",
            },
            "closed_unmerged_disposition": {
                "definition": "closed_at populated and merged_at absent",
                "numerator": int(closed_unmerged.sum()),
                "denominator": int(len(prs)),
                "status": "descriptive_only_not_rejection_or_incorrectness",
            },
            "open_at_cutoff": {
                "numerator": int(open_at_cutoff.sum()),
                "denominator": int(len(prs)),
            },
            "additional_distinct_commits": {
                "definition": "max(distinct PR commit SHA count - 1, 0)",
                "observed_prs": int(revision_observed.sum()),
                "missing_prs": int((~revision_observed).sum()),
                "median": float(additional_commits.median()),
                "p95": float(additional_commits.quantile(0.95)),
                "maximum": int(additional_commits.max()),
                "status": (
                    "ready_complete_case; revision burden, not necessarily reviewer requested"
                ),
            },
            "candidate_non_author_user_review": {
                "event_prs": int(review_event_observed.sum()),
                "denominator": int(len(prs)),
                "median_observed_event_hours": float(review_hours[review_event_observed].median()),
                "median_followup_or_event_hours": float(review_hours.median()),
                "status": "pending_actor_validation_before_human_label",
            },
            "candidate_non_author_user_intervention": {
                "event_prs": int(intervention_observed.sum()),
                "denominator": int(len(prs)),
                "median_observed_event_hours": float(
                    intervention_hours[intervention_observed].median()
                ),
                "median_followup_or_event_hours": float(intervention_hours.median()),
                "status": "pending_actor_validation_before_human_label",
            },
            "candidate_changes_requested": {
                "event_prs": int(changes_requested["pr_id"].nunique()),
                "denominator": int(len(prs)),
                "status": "explicit review state; pending actor validation, not final rejection",
            },
        },
        "source_quality": {
            "commit_rows": int(len(commits)),
            "distinct_pr_commit_rows": int(len(distinct_commits)),
            "duplicate_pr_sha_rows_removed": int(len(commits) - len(distinct_commits)),
            "timeline_rows": int(len(timeline)),
            "timeline_exact_duplicate_rows": int(timeline.duplicated().sum()),
            "review_rows_missing_user_type": int(reviews["user_type"].isna().sum()),
            "review_rows_missing_user": int(reviews["user"].isna().sum()),
            "corrected_inline_comment_rows": int(len(inline_comments)),
            "candidate_inline_comment_prs": int(inline_candidates["pr_id"].nunique()),
        },
        "analysis_guards": [
            "Do not call closed-unmerged rejection, failure, or incorrect code.",
            "Do not call non-author User-account activity human until actor validation passes.",
            "Use repository-clustered or repository-random-intercept models.",
            "Treat time-to-event outcomes as right-censored at closure or the observation cutoff.",
            "Keep annotation development and sealed validation repositories disjoint.",
        ],
    }
    sample_payload = {
        "schema_version": 1,
        "status": "FROZEN_UNLABELED",
        "provenance": provenance,
        "selection": {
            "unit": "pull_request.id",
            "eligibility": "at least one non-author User-account review/comment with nonempty text",
            "seed": ANNOTATION_SEED,
            "split_rule": "sha256(seed:repo_id) modulo 5; values 0-1 development, 2-4 validation",
            "per_agent_counts": ANNOTATION_COUNTS,
            "repository_disjoint": True,
            "development_rows": int(sample["split"].eq("development").sum()),
            "validation_rows": int(sample["split"].eq("validation").sum()),
            "total_rows": int(len(sample)),
        },
        "rows": sample.astype({"id": int, "repo_id": int}).to_dict(orient="records"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.sample_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.sample_out.write_text(json.dumps(sample_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"cohort={len(prs)} annotation_sample={len(sample)} "
        f"status={payload['status']}"
    )


if __name__ == "__main__":
    main()
