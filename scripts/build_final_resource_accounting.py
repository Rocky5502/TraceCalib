"""Materialize final resource accounting for the accepted local core study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ACCEPTED_STATUSES = {"completed_valid_success", "completed_valid_agent_failure"}
AGENT_ORDER = ("mini_swe_agent", "agentless")
MODEL_ORDER = (
    "Qwen/Qwen3-8B",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "google/gemma-3-12b-it",
)
AGENT_LABEL = {"mini_swe_agent": "mini-SWE-agent", "agentless": "Agentless"}
MODEL_LABEL = {
    "Qwen/Qwen3-8B": "Qwen3-8B",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B-Instruct-v0.3",
    "google/gemma-3-12b-it": "Gemma-3-12B-IT",
}
NUMERIC_FIELDS = ("input_tokens", "output_tokens", "tool_calls", "tests_run", "wall_seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latex_int(value: int) -> str:
    return f"{value:,}"


def _load_records(manifest_path: Path, run_root: Path) -> tuple[dict, list[dict], str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_ids = manifest.get("run_ids")
    if not isinstance(run_ids, list) or not run_ids:
        raise ValueError("accepted manifest must contain a non-empty run_ids list")
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("accepted manifest contains duplicate run IDs")
    expected = int(manifest.get("accepted_valid_run_count", -1))
    if expected != len(run_ids):
        raise ValueError(f"accepted manifest count mismatch: {expected} != {len(run_ids)}")

    records: list[dict] = []
    record_hashes: list[tuple[str, str]] = []
    for run_id in run_ids:
        path = run_root / run_id / "run_record.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing accepted run record: {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("run_id") != run_id:
            raise ValueError(f"run ID mismatch in {path}")
        if record.get("status") not in ACCEPTED_STATUSES:
            raise ValueError(f"non-accepted status for {run_id}: {record.get('status')}")
        if record.get("resolved") not in {True, False}:
            raise ValueError(f"missing binary resolved outcome for {run_id}")
        if record.get("agent_id") not in AGENT_LABEL:
            raise ValueError(f"unexpected agent for {run_id}: {record.get('agent_id')}")
        if record.get("model_id") not in MODEL_LABEL:
            raise ValueError(f"unexpected model for {run_id}: {record.get('model_id')}")
        for field in NUMERIC_FIELDS:
            value = record.get(field)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"invalid {field} for {run_id}: {value}")
        records.append(record)
        record_hashes.append((run_id, _sha256(path)))

    canonical = json.dumps(record_hashes, separators=(",", ":"), ensure_ascii=True)
    record_set_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return manifest, records, record_set_sha256


def build(manifest_path: Path, run_root: Path, output_dir: Path) -> dict:
    manifest, records, record_set_sha256 = _load_records(manifest_path, run_root)
    frame = pd.DataFrame(records)
    grouped = (
        frame.groupby(["agent_id", "model_id"], sort=False)
        .agg(
            valid_runs=("run_id", "size"),
            resolved_runs=("resolved", "sum"),
            input_tokens=("input_tokens", "sum"),
            output_tokens=("output_tokens", "sum"),
            tool_calls=("tool_calls", "sum"),
            tests_run=("tests_run", "sum"),
            wall_seconds=("wall_seconds", "sum"),
        )
        .reset_index()
    )
    grouped["accelerator_wall_hours"] = grouped["wall_seconds"] / 3600.0
    grouped["agent_model"] = grouped.apply(
        lambda row: f"{AGENT_LABEL[row['agent_id']]} + {MODEL_LABEL[row['model_id']]}", axis=1
    )
    order = {(agent, model): index for index, (agent, model) in enumerate(
        (agent, model) for agent in AGENT_ORDER for model in MODEL_ORDER
    )}
    grouped["_order"] = grouped.apply(lambda row: order[(row["agent_id"], row["model_id"])], axis=1)
    grouped = grouped.sort_values("_order").reset_index(drop=True)
    if len(grouped) != len(order):
        raise ValueError(f"expected six agent-model groups, found {len(grouped)}")

    columns = [
        "agent_id",
        "model_id",
        "agent_model",
        "valid_runs",
        "resolved_runs",
        "input_tokens",
        "output_tokens",
        "tool_calls",
        "tests_run",
        "accelerator_wall_hours",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "core_resource_accounting.csv"
    grouped[columns].to_csv(csv_path, index=False, float_format="%.4f", lineterminator="\n")

    total = {
        "valid_runs": int(grouped["valid_runs"].sum()),
        "resolved_runs": int(grouped["resolved_runs"].sum()),
        "input_tokens": int(grouped["input_tokens"].sum()),
        "output_tokens": int(grouped["output_tokens"].sum()),
        "tool_calls": int(grouped["tool_calls"].sum()),
        "tests_run": int(grouped["tests_run"].sum()),
        "accelerator_wall_hours": float(grouped["accelerator_wall_hours"].sum()),
    }
    if total["valid_runs"] != int(manifest["accepted_valid_run_count"]):
        raise ValueError("aggregated resource count does not match accepted manifest")

    lines = [
        r"\begin{tabularx}{\textwidth}{Xrrrrrr}",
        r"\toprule",
        (
            r"Agent--model pair & Valid runs & Input tokens & Output tokens & "
            r"Tool calls & Tests & Accel. wall h \\"
        ),
        r"\midrule",
    ]
    for row in grouped.itertuples(index=False):
        lines.append(
            f"{row.agent_model} & {_latex_int(int(row.valid_runs))} & "
            f"{_latex_int(int(row.input_tokens))} & {_latex_int(int(row.output_tokens))} & "
            f"{_latex_int(int(row.tool_calls))} & {_latex_int(int(row.tests_run))} & "
            f"{row.accelerator_wall_hours:.2f} \\\\"
        )
    total_tail = (
        f"{_latex_int(total['tests_run'])} & {total['accelerator_wall_hours']:.2f} " + r"\\"
    )
    lines.extend(
        [
            r"\midrule",
            "Local core total & "
            f"{_latex_int(total['valid_runs'])} & {_latex_int(total['input_tokens'])} & "
            f"{_latex_int(total['output_tokens'])} & {_latex_int(total['tool_calls'])} & "
            + total_tail,
            r"\bottomrule",
            r"\end{tabularx}",
        ]
    )
    tex_path = output_dir / "core_resource_accounting.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    payload = {
        "schema_version": "tracecalib-core-resource-accounting-v1",
        "status": "FINAL_ACCEPTED_LOCAL_CORE",
        "accepted_manifest": str(manifest_path),
        "accepted_manifest_sha256": _sha256(manifest_path),
        "accepted_run_count": total["valid_runs"],
        "record_set_sha256": record_set_sha256,
        "outputs": {
            "csv": str(csv_path),
            "csv_sha256": _sha256(csv_path),
            "tex": str(tex_path),
            "tex_sha256": _sha256(tex_path),
        },
        "totals": total,
        "measurement_scope": {
            "input_output_tokens": (
                "all instrumented request traffic recorded in accepted run records"
            ),
            "accelerator_wall_hours": (
                "sum of accepted local run wall_seconds; not device-utilization hours"
            ),
            "cpu_hours": "unavailable",
            "local_financial_cost_usd": (
                "unavailable; recorded zero values are not interpreted as zero cost"
            ),
            "api_main": "not executed; excluded",
            "rq3_interventions": "not executed; excluded",
        },
    }
    provenance_path = output_dir / "core_resource_accounting.provenance.json"
    provenance_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("artifacts/analysis/accepted_valid_966/accepted_run_manifest.json"),
    )
    parser.add_argument("--run-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/analysis/final_resource_accounting")
    )
    args = parser.parse_args()
    payload = build(args.manifest, args.run_root, args.output_dir)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
