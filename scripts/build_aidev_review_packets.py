from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.profile_aidev_rq4 import non_author_user_events

ACTOR_SAMPLE_SEED = 7341
AUTOMATION_PATTERN = re.compile(
    r"(?:\[bot\]$|bot$|[-_](?:bot|ci|service|automation)$|"
    r"claassistant|coveralls|codecov|auto[-_]?gpt|agent$)",
    re.IGNORECASE,
)


def actor_hash(login: str) -> str:
    return hashlib.sha256(f"aidev-actor-v1:{login.casefold()}".encode()).hexdigest()


def text_present(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("")


def event_rows(
    frame: pd.DataFrame,
    source: str,
    timestamp_column: str,
    event_id_column: str,
) -> pd.DataFrame:
    selected = frame[frame["candidate_non_author_user"] & text_present(frame["body"])].copy()
    return pd.DataFrame(
        {
            "pr_id": selected["pr_id"].astype("int64"),
            "source": source,
            "event_id": selected[event_id_column].astype("int64"),
            "actor_login": selected["user_actor"].astype(str),
            "timestamp": pd.to_datetime(
                selected[timestamp_column], errors="coerce", utc=True
            ),
            "body": selected["body"].astype(str),
        }
    )


def deterministic_actor_sample(actors: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(actors) < n:
        raise ValueError(f"Actor sample requests {n} of only {len(actors)} candidates")
    top_n = min(50, n)
    top = actors.sort_values(["event_count", "actor_login"], ascending=[False, True]).head(top_n)
    remaining = actors[~actors["actor_login"].isin(top["actor_login"])].copy()
    remaining["_rank"] = remaining["actor_login"].map(
        lambda value: hashlib.sha256(
            f"{ACTOR_SAMPLE_SEED}:{str(value).casefold()}".encode()
        ).hexdigest()
    )
    return pd.concat(
        [top, remaining.sort_values("_rank").head(n - top_n).drop(columns="_rank")],
        ignore_index=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build private, blinded AIDev review packets")
    parser.add_argument("--root", type=Path, default=Path("data/raw/aidev"))
    parser.add_argument(
        "--sample",
        type=Path,
        default=Path("data/manifests/frozen/aidev_rq4_annotation_sample.json"),
    )
    parser.add_argument(
        "--annotation-json",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_annotation_packet.json"),
    )
    parser.add_argument(
        "--annotation-csv",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_annotation_packet.csv"),
    )
    parser.add_argument(
        "--development-csv",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_development_annotations.csv"),
    )
    parser.add_argument(
        "--validation-a-csv",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_validation_annotator_a.csv"),
    )
    parser.add_argument(
        "--validation-b-csv",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_validation_annotator_b.csv"),
    )
    parser.add_argument(
        "--adjudication-csv",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_validation_adjudication.csv"),
    )
    parser.add_argument(
        "--actor-csv",
        type=Path,
        default=Path("artifacts/private/aidev_actor_validation_packet.csv"),
    )
    parser.add_argument(
        "--plan-out",
        type=Path,
        default=Path("artifacts/frozen/aidev_review_packet_plan.json"),
    )
    parser.add_argument("--actor-sample-size", type=int, default=200)
    args = parser.parse_args()

    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    sample_rows = pd.DataFrame(sample["rows"])
    prs = pd.read_parquet(args.root / "pull_request.parquet")
    comments = pd.read_parquet(args.root / "pr_comments.parquet")
    reviews = pd.read_parquet(args.root / "pr_reviews.parquet")
    inline = pd.read_parquet(args.root / "pr_review_comments_v2.parquet")

    review_joined = non_author_user_events(reviews, prs)
    comment_joined = non_author_user_events(comments, prs)
    review_to_pr = reviews.set_index("id")["pr_id"]
    inline["pr_id"] = inline["pull_request_review_id"].map(review_to_pr)
    if inline["pr_id"].isna().any():
        raise ValueError("Inline comments contain unknown reviews")
    inline_joined = non_author_user_events(inline, prs)
    events = pd.concat(
        [
            event_rows(review_joined, "review_body", "submitted_at", "id_actor"),
            event_rows(comment_joined, "issue_comment", "created_at_actor", "id_actor"),
            event_rows(inline_joined, "inline_comment", "created_at_actor", "id_actor"),
        ],
        ignore_index=True,
    ).sort_values(["pr_id", "timestamp", "source", "event_id"])

    sample_prs = sample_rows.merge(
        prs[["id", "title", "body"]], on="id", how="left", validate="one_to_one"
    )
    if sample_prs[["title", "body"]].isna().all(axis=1).any():
        raise ValueError("Annotation sample contains a missing PR record")
    packet_rows: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    for row in sample_prs.itertuples(index=False):
        discussion = events[events["pr_id"].eq(row.id)]
        evidence = [
            {
                "source": event.source,
                "event_id": int(event.event_id),
                "actor_id": actor_hash(str(event.actor_login)),
                "timestamp": event.timestamp.isoformat(),
                "body": event.body,
            }
            for event in discussion.itertuples(index=False)
        ]
        packet_rows.append(
            {
                "pr_id": int(row.id),
                "split": row.split,
                "agent": row.agent,
                "title": str(row.title or ""),
                "pr_body": str(row.body or ""),
                "discussion": evidence,
                "labels": {
                    "specification": None,
                    "approach": None,
                    "implementation": None,
                    "testing": None,
                    "operational": None,
                    "none": None,
                    "unclear": None,
                    "primary_category": None,
                    "confidence": None,
                    "evidence_event_ids": [],
                    "rationale": None,
                    "annotator": None,
                    "annotated_at_utc": None,
                },
            }
        )
        flat_rows.append(
            {
                "pr_id": int(row.id),
                "split": row.split,
                "agent": row.agent,
                "title": str(row.title or ""),
                "pr_body": str(row.body or ""),
                "discussion_json": json.dumps(evidence, ensure_ascii=False),
                "specification": "",
                "approach": "",
                "implementation": "",
                "testing": "",
                "operational": "",
                "none": "",
                "unclear": "",
                "primary_category": "",
                "confidence": "",
                "evidence_event_ids": "",
                "rationale": "",
                "annotator": "",
                "annotated_at_utc": "",
            }
        )

    actor_summary = (
        events.groupby("actor_login")
        .agg(
            event_count=("event_id", "size"),
            pr_count=("pr_id", "nunique"),
            source_count=("source", "nunique"),
        )
        .reset_index()
    )
    actor_sample = deterministic_actor_sample(actor_summary, args.actor_sample_size)
    actor_sample["profile_url"] = actor_sample["actor_login"].map(
        lambda value: f"https://github.com/{value}"
    )
    actor_sample["automation_name_flag"] = actor_sample["actor_login"].map(
        lambda value: bool(AUTOMATION_PATTERN.search(str(value)))
    )
    actor_sample["manual_label"] = ""
    actor_sample["reviewer"] = ""
    actor_sample["evidence_notes"] = ""
    actor_sample["reviewed_at_utc"] = ""

    annotation_payload = {
        "schema_version": 1,
        "status": "UNLABELED_OUTCOME_BLINDED",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "codebook": "docs/RQ4_ANNOTATION_CODEBOOK.md",
        "forbidden_fields_omitted": [
            "state",
            "closed_at",
            "merged_at",
            "commit_count",
            "review_state",
        ],
        "rows": packet_rows,
    }
    for path in (
        args.annotation_json,
        args.annotation_csv,
        args.development_csv,
        args.validation_a_csv,
        args.validation_b_csv,
        args.adjudication_csv,
        args.actor_csv,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.annotation_json.write_text(
        json.dumps(annotation_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    flat = pd.DataFrame(flat_rows)
    development = flat[flat["split"].eq("development")].copy()
    validation = flat[flat["split"].eq("validation")].copy()
    flat.to_csv(args.annotation_csv, index=False, encoding="utf-8-sig")
    development.to_csv(args.development_csv, index=False, encoding="utf-8-sig")
    validation.to_csv(args.validation_a_csv, index=False, encoding="utf-8-sig")
    validation.to_csv(args.validation_b_csv, index=False, encoding="utf-8-sig")
    validation.to_csv(args.adjudication_csv, index=False, encoding="utf-8-sig")
    actor_sample.to_csv(args.actor_csv, index=False, encoding="utf-8-sig")

    plan = {
        "schema_version": 1,
        "status": "PACKETS_BUILT_LABELS_PENDING",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "annotation": {
            "rows": len(packet_rows),
            "development_rows": sum(row["split"] == "development" for row in packet_rows),
            "validation_rows": sum(row["split"] == "validation" for row in packet_rows),
            "validation_independent_annotation_rows": 2
            * sum(row["split"] == "validation" for row in packet_rows),
            "validation_adjudication_rows": sum(
                row["split"] == "validation" for row in packet_rows
            ),
            "discussion_events": int(
                sum(len(row["discussion"]) for row in packet_rows)
            ),
            "outcome_blinded": True,
            "private_packet_committed": False,
        },
        "actor_validation": {
            "candidate_accounts": int(len(actor_summary)),
            "sampled_accounts": int(len(actor_sample)),
            "top_frequency_accounts": min(50, args.actor_sample_size),
            "remaining_selection_seed": ACTOR_SAMPLE_SEED,
            "name_flag_is_label": False,
            "allowed_manual_labels": ["human", "automation_or_agent", "unclear"],
            "private_packet_committed": False,
        },
        "guards": [
            "No merge, closure, commit-count, or review-state field appears in annotation packets.",
            "Actor hashes replace logins in the uncertainty packet.",
            "Automation name flags are triage aids and never substitute for manual labels.",
        ],
    }
    args.plan_out.parent.mkdir(parents=True, exist_ok=True)
    args.plan_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        f"annotation_rows={len(packet_rows)} actor_sample={len(actor_sample)} "
        f"discussion_events={plan['annotation']['discussion_events']}"
    )


if __name__ == "__main__":
    main()
