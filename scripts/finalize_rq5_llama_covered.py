"""Join the audited Llama overlays and render only the completed 90-cell cohort."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from scripts import continue_rq5_llama_mini as blocks
from scripts import recover_rq5_llama_native_probes as recovery
from scripts import render_rq5_llama_mini_tranche as renderer
from scripts import run_rq5_llama_covered_forward as forward
from scripts import run_rq5_llama_mini_extension as runner
from scripts.analyze_rq5_llama_mini_resources import compare, plot
from tracecalib.features.prefix import CHECKPOINTS, read_trace

RESULTS = Path("artifacts/analysis/rq5_local")


def verified_sources() -> tuple[dict, list[str]]:
    correction = runner.load(recovery.AUDIT)
    continuation = runner.load(forward.SUMMARY)
    if (
        correction["status"] != "PASS_ALL_FOUR_LLAMA_PREFIX_RECOVERIES"
        or continuation["status"] != "PASS_ALL_13_UNTOUCHED"
        or continuation["manifest_sha256"] != recovery.sha(forward.FREEZE)
        or len(correction["rows"]) != 4
        or len(continuation["rows"]) != 13
    ):
        raise ValueError("A complete, accepted Llama cohort is required")
    sources = {}
    hashes = [recovery.sha(recovery.AUDIT), recovery.sha(forward.SUMMARY)]
    superseded = {row["run_id"] for row in correction["rows"]}
    for batch in range(1, 27):
        freeze, audit, root = blocks.paths(batch)
        data = runner.load(audit)
        if data["manifest_sha256"] != recovery.sha(freeze):
            raise ValueError("Original run receipt changed")
        hashes.append(recovery.sha(audit))
        for row in data["rows"]:
            run_id = row["run_id"]
            if run_id in superseded:
                continue
            if not row["accepted"] or run_id in sources:
                raise ValueError("Unexpected missing disposition or duplicate original run")
            sources[run_id] = (root / run_id, row["trace"], row["resolved"], False)
    for row in correction["rows"]:
        run_id = row["run_id"]
        if not row["accepted"] or run_id in sources:
            raise ValueError("Ambiguous correction lineage")
        sources[run_id] = (
            recovery.OUT / run_id,
            {"record_sha256": row["record_sha256"], "trace_sha256": row["restored_trace_sha256"]},
            row["resolved"],
            True,
        )
    for row in continuation["rows"]:
        run_id = row["run_id"]
        if not row["accepted"] or run_id in sources:
            raise ValueError("Forward run duplicates an already attempted run")
        sources[run_id] = (
            forward.ROOT / f"batch{row['batch']:02d}" / run_id,
            row["trace"],
            row["resolved"],
            False,
        )
    approved = {row["cell_id"] for row in runner.load(runner.CANDIDATE)["cells"]}
    if len(approved) != 90 or set(sources) != approved:
        raise ValueError("Accepted cells differ from the prospectively selected cohort")
    return sources, hashes


def assemble() -> tuple[dict, dict]:
    sources, hashes = verified_sources()
    grouped = defaultdict(list)
    rows = []
    for run_id, (directory, expected, resolved, corrected) in sorted(sources.items()):
        record_path, trace_path = (
            directory / "run_record.json",
            directory / "normalized_trace.jsonl",
        )
        record = runner.load(record_path)
        if (
            recovery.sha(record_path) != expected["record_sha256"]
            or recovery.sha(trace_path) != expected["trace_sha256"]
            or record["run_id"] != run_id
            or record["model_revision"] != recovery.REVISION
            or record["agent_id"] != "mini_swe_agent"
            or (not corrected and record["resolved"] != resolved)
        ):
            raise ValueError("Accepted trace, scaffold, or resolution provenance changed")
        probes = [
            event for event in read_trace(trace_path) if event.event_type == "uncertainty_probe"
        ]
        if tuple(probe.progress for probe in probes) != tuple(CHECKPOINTS):
            raise ValueError("Every accepted trace must contain all four frozen checkpoints")
        for probe in probes:
            score = probe.uncertainty["verbal_confidence"]
            if not 0.0 <= score <= 1.0:
                raise ValueError("Probe confidence lies outside its frozen domain")
            grouped[(record["condition"], probe.progress)].append((score, resolved, corrected))
        rows.append(
            {
                "task": record["task_id"],
                "condition": record["condition"],
                "resolved": resolved,
                "input_tokens_including_probes": record["input_tokens"],
                "output_tokens_including_probes": record["output_tokens"],
                "agent_and_probe_wall_seconds": record["wall_seconds"],
                "run_record_sha256": expected["record_sha256"],
                "trace_sha256": expected["trace_sha256"],
                "prefix_recovered": corrected,
            }
        )
    conditions = []
    for name in renderer.CONDITION_NAMES:
        selected = [row for row in rows if row["condition"] == name]
        conditions.append(
            {
                "condition": name,
                "tasks": len(selected),
                "resolved": sum(r["resolved"] for r in selected),
                "input_tokens_including_probes": sum(
                    r["input_tokens_including_probes"] for r in selected
                ),
                "output_tokens_including_probes": sum(
                    r["output_tokens_including_probes"] for r in selected
                ),
                "median_agent_and_probe_wall_seconds": median(
                    r["agent_and_probe_wall_seconds"] for r in selected
                ),
            }
        )
    source = {"audit_sha256": hashes, "rows": rows, "condition_totals": conditions}
    result = compare(source, 30)
    result["probe_confidence"] = [
        {
            "condition": name,
            "checkpoint": point,
            "n": len(entries),
            "resolved": sum(y for _, y, _ in entries),
            "mean_raw_confidence": mean(p for p, _, _ in entries),
            "brier_raw_unfitted": mean((p - y) ** 2 for p, y, _ in entries),
            "complete_native_without_recovery_n": sum(not fixed for _, _, fixed in entries),
            "strict_mean_raw_confidence": mean(p for p, _, fixed in entries if not fixed),
            "strict_brier_raw_unfitted": mean((p - y) ** 2 for p, y, fixed in entries if not fixed),
        }
        for (name, point), entries in sorted(grouped.items())
    ]
    result["interpretation"] = (
        "Frozen verbal scores are raw, unfitted probes. Single-class runs do not establish "
        "discrimination or transferable calibration. Token totals contain native plus approved "
        "replacement probes once. Wall time remains the original elapsed observation."
    )
    correction = runner.load(recovery.AUDIT)
    result["obsolete_probe_overhead"] = {
        name: sum(row["obsolete_probe_overhead"][name] for row in correction["rows"])
        for name in correction["rows"][0]["obsolete_probe_overhead"]
    }
    return source, result


def latex(source: dict) -> str:
    lines = [
        "% Generated by scripts/finalize_rq5_llama_covered.py",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Condition & Resolved & Input tokens & Output tokens \\",
        r"\midrule",
    ]
    for row in source["condition_totals"]:
        lines.append(
            f"{renderer.CONDITION_NAMES[row['condition']]} & {row['resolved']}/{row['tasks']} & "
            f"{row['input_tokens_including_probes']:,} & {row['output_tokens_including_probes']:,}"
            + r" \\"
        )
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    source, analysis = assemble()
    data = args.out / "llama_mini_final_reconciled.json"
    tex = args.out / "llama_mini_final_reconciled.tex"
    figure = args.out / "llama_mini_final_resources.pdf"
    if any(path.exists() for path in (data, tex, figure)):
        raise ValueError("Preserve earlier terminal analysis artifacts")
    recovery.write(data, {"source": source, "analysis": analysis})
    with tex.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(latex(source))
    plot(analysis, figure)
    print("PASS: final 90-cell Llama accounting, analysis, table and vector figure", flush=True)
