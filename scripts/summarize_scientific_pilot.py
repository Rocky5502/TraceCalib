from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STAGES = ("specification", "retrieval", "planning", "generation", "execution", "repair")
MODEL_LABELS = {
    "Qwen/Qwen3-8B": "Qwen3-8B",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B",
}
AGENT_LABELS = {"mini_swe_agent": "mini-SWE-agent", "agentless": "Agentless"}
CONDITION_LABELS = {
    "clean": "Clean",
    "ambiguous_specification": "Ambiguity",
    "retrieval_degradation": "Retrieval degradation",
}
STRONG_SECRET_PATTERNS = {
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    "assigned_secret": re.compile(
        r"\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|DEEPSEEK_API_KEY|GEMINI_API_KEY|"
        r"SILICONFLOW_API_KEY|HF_TOKEN)"
        r"\s*=\s*[^.\s][^\s]{7,}",
        re.IGNORECASE,
    ),
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_row(
    run_id: str, record: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, Any]:
    actions = [str(event["action"]) for event in events if event.get("action")]
    stage_values = [str(event.get("stage", "other")) for event in events]
    stage_counts = Counter(stage_values)
    transitions = sum(
        left != right for left, right in zip(stage_values, stage_values[1:], strict=False)
    )
    consecutive_repeats = sum(
        left == right for left, right in zip(actions, actions[1:], strict=False)
    )
    uncertainty_values = sum(len(event.get("uncertainty", {})) for event in events)
    row: dict[str, Any] = {
        "run_id": run_id,
        "event_count": len(events),
        "stage_coverage_count": sum(stage_counts[stage] > 0 for stage in STAGES),
        "stage_transition_count": transitions,
        "action_count": len(actions),
        "unique_action_count": len(set(actions)),
        "repeated_action_count": len(actions) - len(set(actions)),
        "consecutive_repeated_action_count": consecutive_repeats,
        "tool_error_count": sum(bool(event.get("tool_error")) for event in events),
        "uncertainty_value_count": uncertainty_values,
        "input_tokens": int(record.get("input_tokens", 0)),
        "output_tokens": int(record.get("output_tokens", 0)),
        "tool_calls": int(record.get("tool_calls", 0)),
        "tests_run": int(record.get("tests_run", 0)),
        "wall_seconds": float(record.get("wall_seconds", 0.0)),
    }
    denominator = max(len(events), 1)
    for stage in STAGES:
        row[f"{stage}_event_count"] = stage_counts[stage]
        row[f"{stage}_event_fraction"] = round(stage_counts[stage] / denominator, 6)
    return row


def secret_scan(paths: list[Path]) -> dict[str, Any]:
    findings: list[dict[str, str]] = []
    scanned = 0
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in {
            ".json",
            ".jsonl",
            ".log",
            ".md",
            ".csv",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned += 1
        for label, pattern in STRONG_SECRET_PATTERNS.items():
            if pattern.search(text):
                findings.append({"path": path.as_posix(), "pattern": label})
    return {"files_scanned": scanned, "finding_count": len(findings), "findings": findings}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render_figure(path: Path, rows: list[dict[str, Any]]) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1500, 880
    image = Image.new("RGB", (width, height), "#fbfcfe")
    draw = ImageDraw.Draw(image)
    font_dir = Path("C:/Windows/Fonts")
    regular = ImageFont.truetype(str(font_dir / "arial.ttf"), 28)
    small = ImageFont.truetype(str(font_dir / "arial.ttf"), 23)
    bold = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 29)
    title = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 40)
    subtitle = ImageFont.truetype(str(font_dir / "arial.ttf"), 25)
    draw.text(
        (70, 48), "Pilot task resolution by model, agent, and condition", fill="#202633", font=title
    )
    draw.text(
        (70, 108),
        "Resolved / valid SWE-bench evaluations; n = 143 valid cells, one infrastructure exclusion",
        fill="#5a6474",
        font=subtitle,
    )

    labels = [
        ("Qwen3-8B", "mini-SWE-agent"),
        ("Qwen3-8B", "Agentless"),
        ("Mistral-7B", "mini-SWE-agent"),
        ("Mistral-7B", "Agentless"),
    ]
    columns = ["Clean", "Ambiguity", "Retrieval degradation", "Overall"]
    lookup = {(row["model"], row["agent"], row["condition"]): row for row in rows}
    left, top, cell_w, cell_h = 430, 220, 245, 125
    for column, label in enumerate(columns):
        box = draw.textbbox((0, 0), label, font=small)
        x = left + column * cell_w + (cell_w - (box[2] - box[0])) / 2
        draw.text((x, top - 55), label, fill="#303846", font=small)

    def cell_color(rate: float) -> str:
        start = (231, 239, 250)
        end = (38, 91, 157)
        strength = min(max(rate / 0.35, 0.0), 1.0)
        rgb = tuple(round(a + (b - a) * strength) for a, b in zip(start, end, strict=True))
        return "#" + "".join(f"{value:02x}" for value in rgb)

    for row_index, (model, agent) in enumerate(labels):
        y = top + row_index * cell_h
        draw.text((70, y + 23), model, fill="#202633", font=bold)
        draw.text((70, y + 63), agent, fill="#5a6474", font=regular)
        group = [entry for entry in rows if entry["model"] == model and entry["agent"] == agent]
        for column, condition in enumerate(columns):
            if condition == "Overall":
                valid = sum(int(entry["valid"]) for entry in group)
                resolved = sum(int(entry["resolved"]) for entry in group)
            else:
                entry = lookup[(model, agent, condition)]
                valid, resolved = int(entry["valid"]), int(entry["resolved"])
            rate = resolved / valid if valid else 0.0
            x = left + column * cell_w
            draw.rounded_rectangle(
                (x + 8, y + 7, x + cell_w - 8, y + cell_h - 8),
                radius=12,
                fill=cell_color(rate),
                outline="#c9d1dd",
                width=2,
            )
            ink = "#ffffff" if rate >= 0.18 else "#202633"
            text = f"{resolved}/{valid}"
            pct = f"{rate * 100:.1f}%"
            text_box = draw.textbbox((0, 0), text, font=bold)
            pct_box = draw.textbbox((0, 0), pct, font=small)
            draw.text(
                (x + (cell_w - (text_box[2] - text_box[0])) / 2, y + 28),
                text,
                fill=ink,
                font=bold,
            )
            draw.text(
                (x + (cell_w - (pct_box[2] - pct_box[0])) / 2, y + 70),
                pct,
                fill=ink,
                font=small,
            )
    draw.text(
        (70, 760),
        "Denominators are valid cells, not attempted runs. The excluded Qwen/Agentless "
        "ambiguity cell exceeded the frozen 32k context limit.",
        fill="#5a6474",
        font=small,
    )
    draw.text(
        (70, 810),
        "Source: frozen TraceCalib-SE 12-task scientific pilot, SWE-bench Verified@c104f84.",
        fill="#5a6474",
        font=small,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile and report the scientific pilot")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    generated = datetime.now(UTC).isoformat()
    plan_path = root / "artifacts/scientific_pilot_plan.json"
    plan = read_json(plan_path)
    expected = plan["cells"]
    if len(expected) != 144 or len({cell["run_id"] for cell in expected}) != 144:
        raise SystemExit("Expected exactly 144 unique frozen pilot cells")

    cell_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    group_values: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    revisions: dict[str, set[str]] = defaultdict(set)
    harness_revisions: set[str] = set()
    run_paths: list[Path] = []
    started: list[datetime] = []
    completed: list[datetime] = []
    wall_seconds: list[float] = []
    total_bytes = 0

    for cell in expected:
        run_id = cell["run_id"]
        run_dir = root / "artifacts/runs" / run_id
        record_path = run_dir / "run_record.json"
        summary_path = run_dir / "evaluation/summary.json"
        record = read_json(record_path) if record_path.is_file() else {}
        summary = read_json(summary_path) if summary_path.is_file() else {}
        valid = bool(summary)
        status = str(record.get("status", "missing"))
        resolved = bool(summary.get("resolved")) if valid else False
        empty_patch = bool(summary.get("empty_patch")) if valid else True
        model_id = str(record.get("model_id", cell["model_key"]))
        agent_id = str(record.get("agent_id", cell["agent_id"]))
        condition = str(record.get("condition", cell["condition"]))
        if record:
            revisions[f"model:{model_id}"].add(str(record.get("model_revision")))
            revisions[f"agent:{agent_id}"].add(str(record.get("agent_revision")))
            if record.get("requested_at_utc"):
                started.append(
                    datetime.fromisoformat(str(record["requested_at_utc"]).replace("Z", "+00:00"))
                )
            if record.get("completed_at_utc"):
                completed.append(
                    datetime.fromisoformat(str(record["completed_at_utc"]).replace("Z", "+00:00"))
                )
            wall_seconds.append(float(record.get("wall_seconds", 0.0)))
        if summary.get("harness_revision"):
            harness_revisions.add(str(summary["harness_revision"]))
        events = read_jsonl(run_dir / "normalized_trace.jsonl")
        feature_rows.append(feature_row(run_id, record, events))
        group = group_values[(model_id, agent_id, condition)]
        group["expected"] += 1
        group["valid"] += int(valid)
        group["resolved"] += int(resolved)
        group["nonempty_patch"] += int(valid and not empty_patch)
        group["infrastructure"] += int(status.startswith("infrastructure_failure"))
        row = {
            "run_id": run_id,
            "instance_id": cell["instance_id"],
            "model_id": model_id,
            "agent_id": agent_id,
            "condition": condition,
            "status": status,
            "valid": valid,
            "resolved": resolved if valid else "",
            "empty_patch": empty_patch if valid else "",
            "input_tokens": int(record.get("input_tokens", 0)),
            "output_tokens": int(record.get("output_tokens", 0)),
            "tool_calls": int(record.get("tool_calls", 0)),
            "tests_run": int(record.get("tests_run", 0)),
            "wall_seconds": round(float(record.get("wall_seconds", 0.0)), 6),
            "evaluation_sha256": sha256(summary_path) if valid else "",
        }
        cell_rows.append(row)
        if run_dir.is_dir():
            files = [path for path in run_dir.rglob("*") if path.is_file()]
            run_paths.extend(files)
            total_bytes += sum(path.stat().st_size for path in files)

    primary_valid = sum(bool(row["valid"]) for row in cell_rows)
    primary_resolved = sum(row["resolved"] is True for row in cell_rows)
    primary_infra = sum(
        str(row["status"]).startswith("infrastructure_failure") for row in cell_rows
    )
    if primary_valid + primary_infra != 144:
        raise SystemExit("Pilot ledger has missing or unclassified primary cells")

    grouped_rows: list[dict[str, Any]] = []
    figure_rows: list[dict[str, Any]] = []
    for (model_id, agent_id, condition), counts in sorted(group_values.items()):
        valid = counts["valid"]
        resolved = counts["resolved"]
        grouped_rows.append(
            {
                "model_id": model_id,
                "agent_id": agent_id,
                "condition": condition,
                "expected": counts["expected"],
                "valid": valid,
                "resolved": resolved,
                "resolution_rate": round(resolved / valid, 6) if valid else "",
                "nonempty_patch": counts["nonempty_patch"],
                "nonempty_patch_rate": round(counts["nonempty_patch"] / valid, 6) if valid else "",
                "infrastructure": counts["infrastructure"],
            }
        )
        figure_rows.append(
            {
                "model": MODEL_LABELS.get(model_id, model_id),
                "agent": AGENT_LABELS.get(agent_id, agent_id),
                "condition": CONDITION_LABELS.get(condition, condition),
                "valid": valid,
                "resolved": resolved,
                "resolution_rate": round(resolved / valid, 6) if valid else "",
                "nonempty_patch": counts["nonempty_patch"],
            }
        )

    attempt_rows: list[dict[str, Any]] = []
    historical_completed_infra = 0
    controlled_partials = 0
    attempts_root = root / "artifacts/private/interrupted_attempts"
    for attempt_dir in sorted(path for path in attempts_root.iterdir() if path.is_dir()):
        metadata = read_json(attempt_dir / "attempt.json")
        records = [read_json(path) for path in attempt_dir.rglob("run_record.json")]
        infra = sum(
            str(record.get("status", "")).startswith("infrastructure_failure") for record in records
        )
        historical_completed_infra += infra
        categories = metadata.get("preserved_categories", {})
        partials = int(categories.get("controlled_shutdown_partial", 0))
        if not categories:
            partials = sum(
                run.get("prior_state") == "partial_missing_run_record"
                for run in metadata.get("runs", [])
            )
        controlled_partials += partials
        attempt_rows.append(
            {
                "attempt": attempt_dir.name,
                "classification": metadata.get("classification", ""),
                "completed_infrastructure_records": infra,
                "controlled_partial_starts": partials,
                "recoverable": bool(metadata.get("recoverable")),
            }
        )

    completed_attempts = primary_valid + primary_infra + historical_completed_infra
    all_starts = completed_attempts + controlled_partials
    secret = secret_scan(run_paths)
    summary = {
        "schema_version": 1,
        "generated_at_utc": generated,
        "scope": "12 tasks x 2 models x 2 agents x 3 conditions",
        "primary_matrix": {
            "expected_cells": 144,
            "valid_cells": primary_valid,
            "resolved_cells": primary_resolved,
            "unresolved_valid_cells": primary_valid - primary_resolved,
            "infrastructure_cells": primary_infra,
            "infrastructure_rate": primary_infra / 144,
            "valid_coverage": primary_valid / 144,
        },
        "operational_attempt_ledger": {
            "completed_attempts": completed_attempts,
            "completed_infrastructure_attempts": primary_infra + historical_completed_infra,
            "completed_infrastructure_rate": (primary_infra + historical_completed_infra)
            / completed_attempts,
            "controlled_partial_starts": controlled_partials,
            "all_recorded_starts": all_starts,
            "nonvalid_start_rate_upper_bound": (
                primary_infra + historical_completed_infra + controlled_partials
            )
            / all_starts,
        },
        "resource_accounting": {
            "input_tokens": sum(int(row["input_tokens"]) for row in cell_rows),
            "output_tokens": sum(int(row["output_tokens"]) for row in cell_rows),
            "tool_calls": sum(int(row["tool_calls"]) for row in cell_rows),
            "tests_run": sum(int(row["tests_run"]) for row in cell_rows),
            "sum_run_wall_seconds": sum(wall_seconds),
            "median_run_wall_seconds": statistics.median(wall_seconds),
            "pilot_elapsed_window_seconds": (max(completed) - min(started)).total_seconds(),
            "artifact_bytes": total_bytes,
            "estimated_cost_usd": 0.0,
        },
        "revisions": {key: sorted(values) for key, values in sorted(revisions.items())},
        "harness_revisions": sorted(harness_revisions),
        "secret_scan": secret,
        "groups": grouped_rows,
        "quality_findings": [
            {
                "severity": "high",
                "finding": (
                    "Mistral-7B with Agentless produced zero non-empty patches in 36 valid cells."
                ),
                "interpretation": (
                    "Retain as an adverse endpoint result; do not post-hoc tune or exclude it."
                ),
            },
            {
                "severity": "medium",
                "finding": (
                    "One Qwen/Agentless ambiguity cell exceeded the frozen "
                    "32768-token context limit."
                ),
                "interpretation": (
                    "Protocol exclusion; report denominator 143 and do not apply "
                    "task-specific context tuning."
                ),
            },
        ],
        "decision": "GO WITH AMENDMENT",
    }

    artifact_dir = root / "artifacts/pilot_results"
    source_dir = root / "reports/figures/source_data"
    write_csv(artifact_dir / "pilot_cells.csv", cell_rows)
    write_csv(artifact_dir / "pilot_features.csv", feature_rows)
    write_csv(artifact_dir / "pilot_groups.csv", grouped_rows)
    write_csv(artifact_dir / "attempt_ledger.csv", attempt_rows)
    write_csv(source_dir / "pilot_resolution_matrix.csv", figure_rows)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "pilot_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    render_figure(root / "reports/figures/pilot_resolution_matrix.png", figure_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
