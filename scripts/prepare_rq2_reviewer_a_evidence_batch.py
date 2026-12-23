"""Prepare a compact, recommendation-free Reviewer-A evidence-card batch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from prepare_rq2_stage_annotation import _evidence_cards


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _concise(value: object, limit: int = 280) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else f"{text[: limit - 1].rstrip()}…"


def _report(payload: dict[str, Any]) -> str:
    sections: list[str] = []
    for case in payload["cases"]:
        bullets: list[str] = []
        grouped_cards: list[dict[str, Any]] = []
        grouped_by_content: dict[tuple[object, ...], dict[str, Any]] = {}
        for card in case["evidence_cards"]:
            content_key = tuple(
                card[key]
                for key in (
                    "event_description",
                    "trace_text",
                    "tool_call",
                    "retrieval_references",
                    "observable_feedback",
                )
            )
            grouped = grouped_by_content.get(content_key)
            if grouped is None:
                grouped = {**card, "event_ids": [card["event_id"]]}
                grouped_by_content[content_key] = grouped
                grouped_cards.append(grouped)
            else:
                grouped["event_ids"].append(card["event_id"])
        for card in grouped_cards:
            suffix = ", ".join(event_id.rsplit("-", 1)[-1] for event_id in card["event_ids"])
            parts = [_concise(card["event_description"], 140)]
            for label, key in (
                ("Trace", "trace_text"),
                ("Tool", "tool_call"),
                ("References", "retrieval_references"),
                ("Feedback", "observable_feedback"),
            ):
                if card[key]:
                    parts.append(f"{label}: {_concise(card[key])}")
            bullets.append(f"- `{suffix}` — {' '.join(parts)}")
        evidence_note = (
            "\n\nEvidence note: This packet contains fewer than three informative trajectory "
            "events; do not force a substantive label if the available evidence is insufficient."
            if case["reviewability"] == "LIMITED_EVIDENCE"
            else ""
        )
        sections.append(
            f"## {case['packet_id']}\n\n"
            f"Problem: {_concise(case['neutral_case_summary'], 500)}\n\n"
            + "\n".join(bullets)
            + evidence_note
        )
    labels = ", ".join(f"`{label}`" for label in payload["allowed_primary_labels"])
    return (
        "# RQ2 Reviewer-A neutral evidence cards\n\n"
        "Question: **What is the dominant actionable uncertainty/failure-risk stage evidenced "
        "in this trajectory?**\n\n"
        + "\n\n".join(sections)
        + f"\n\nAllowed primary labels: {labels}.\n\n"
        "No AI recommendation, outcome, prediction, model/agent/condition identity, or "
        "Reviewer-B label is included.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    source_payload = json.loads(args.payload.read_text(encoding="utf-8"))
    selected_records = sorted(
        (
            record
            for record in manifest["records"]
            if args.start <= int(record["reviewer_a_order"]) < args.start + args.count
        ),
        key=lambda record: int(record["reviewer_a_order"]),
    )
    if len(selected_records) != args.count:
        raise ValueError(f"expected {args.count} packet records, found {len(selected_records)}")

    features_path = Path(manifest["source"]["feature_path"])
    identity_rows = pd.read_parquet(
        features_path, columns=["run_id", "model_id", "agent_id", "condition"]
    ).drop_duplicates("run_id")
    identities = identity_rows.set_index("run_id").to_dict("index")
    case_by_id = {case["packet_id"]: case for case in source_payload["cases"]}
    cases: list[dict[str, Any]] = []
    for record in selected_records:
        packet_id = str(record["packet_id"])
        run_id = str(record["run_id"])
        run_dir = args.runs_root / run_id
        trace_path = run_dir / "normalized_trace.jsonl"
        native_path = run_dir / "native_trajectory.json"
        if _sha256(trace_path) != record["normalized_trace_sha256"]:
            raise ValueError(f"trace hash drift for {packet_id}")
        if _sha256(native_path) != record["native_trajectory_sha256"]:
            raise ValueError(f"native trajectory hash drift for {packet_id}")
        trace = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        native = json.loads(native_path.read_text(encoding="utf-8"))
        identity = identities[run_id]
        identity_values = [
            run_id,
            str(identity["model_id"]),
            str(identity["agent_id"]),
            str(identity["condition"]),
        ]
        cards = _evidence_cards(packet_id, trace, native, identity_values)
        informative = sum(
            bool(
                card["trace_text"]
                or card["tool_call"]
                or card["retrieval_references"]
                or card["observable_feedback"]
            )
            for card in cards
        )
        cases.append(
            {
                "packet_id": packet_id,
                "neutral_case_summary": case_by_id[packet_id]["neutral_case_summary"],
                "evidence_cards": cards,
                "card_count": len(cards),
                "informative_card_count": informative,
                "reviewability": "REVIEWABLE" if informative >= 3 else "LIMITED_EVIDENCE",
            }
        )

    output = {
        "schema_version": "rq2-reviewer-a-neutral-card-batch-v1",
        "status": "NEUTRAL_RECOMMENDATION_FREE",
        "reviewer_a_orders": [args.start, args.start + args.count - 1],
        "allowed_primary_labels": source_payload["primary_labels"],
        "cases": cases,
        "ai_recommendation_included": False,
        "reviewer_b_label_included": False,
        "outcome_included": False,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_report.write_text(_report(output), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PREPARED",
                "packets": [case["packet_id"] for case in cases],
                "cards": sum(case["card_count"] for case in cases),
                "informative_cards": sum(case["informative_card_count"] for case in cases),
            }
        )
    )


if __name__ == "__main__":
    main()
