"""Build the final sample-characteristics table from frozen accepted inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ACCEPTED_STATUSES = {"completed_valid_success", "completed_valid_agent_failure"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _median_iqr(values: pd.Series) -> tuple[float, float, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        raise ValueError("cannot summarize an empty numeric series")
    return (
        float(numeric.median()),
        float(numeric.quantile(0.25)),
        float(numeric.quantile(0.75)),
    )


def _format_interval(values: tuple[float, float, float], *, decimals: int = 1) -> str:
    median, low, high = values
    return f"{median:,.{decimals}f} [{low:,.{decimals}f}--{high:,.{decimals}f}]"


def _latex_escape(value: str) -> str:
    return value.replace("%", r"\%")


def build(
    manifest_path: Path,
    run_root: Path,
    agreement_path: Path,
    output_dir: Path,
    *,
    expected_run_count: int | None = 966,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
    run_ids = manifest.get("run_ids")
    if not isinstance(run_ids, list) or not run_ids:
        raise ValueError("accepted manifest must contain a non-empty run_ids list")
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("accepted manifest contains duplicate run IDs")
    if expected_run_count is not None and len(run_ids) != expected_run_count:
        raise ValueError(f"expected {expected_run_count} accepted runs, found {len(run_ids)}")
    if int(manifest.get("accepted_valid_run_count", -1)) != len(run_ids):
        raise ValueError("accepted manifest count does not match run_ids")

    records: list[dict] = []
    record_hashes: list[tuple[str, str]] = []
    for run_id in run_ids:
        path = run_root / run_id / "run_record.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("run_id") != run_id:
            raise ValueError(f"run ID mismatch in {path}")
        if record.get("status") not in ACCEPTED_STATUSES:
            raise ValueError(f"non-accepted status for {run_id}: {record.get('status')}")
        if record.get("resolved") not in {True, False}:
            raise ValueError(f"missing binary outcome for {run_id}")
        deployment = str(record.get("deployment") or "").lower()
        if "local" not in deployment:
            raise ValueError(f"accepted core record is not a local deployment: {run_id}")
        records.append(record)
        record_hashes.append((run_id, _sha256(path)))

    frame = pd.DataFrame(records)
    for column in ("input_tokens", "output_tokens"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if frame[column].lt(0).any():
            raise ValueError(f"negative values in {column}")
    frame["total_tokens"] = frame["input_tokens"] + frame["output_tokens"]

    event_coverage = (
        frame.assign(recorded=frame["normalized_event_count"].notna())
        .groupby("agent_id", sort=True)["recorded"]
        .agg(["sum", "count"])
        .reset_index()
        .to_dict(orient="records")
    )
    event_rows = frame.loc[frame["normalized_event_count"].notna()].copy()
    event_agents = sorted(event_rows["agent_id"].unique().tolist())
    if event_agents != ["agentless"]:
        raise ValueError(f"unexpected normalized-event coverage: {event_agents}")

    packet_count = int(agreement["packet_count"])
    exact_count = int(agreement["primary_exact_agreement_count"])
    raw_agreement = float(agreement["primary_raw_agreement"])
    raw_low, raw_high = agreement["primary_raw_agreement_wilson_95_ci"]
    kappa = float(agreement["primary_cohen_kappa"])
    kappa_low, kappa_high = agreement["primary_cohen_kappa_bootstrap_95_ci"]
    if exact_count > packet_count or abs(raw_agreement - exact_count / packet_count) > 1e-12:
        raise ValueError("agreement counts and proportion are inconsistent")

    task_count = int(frame["task_id"].nunique())
    repository_count = int(frame["repository"].nunique())
    resolved_count = int(frame["resolved"].sum())
    failure_count = int((~frame["resolved"]).sum())
    event_n = len(event_rows)
    token_n = len(frame)
    event_summary = _median_iqr(event_rows["normalized_event_count"])
    token_summary = _median_iqr(frame["total_tokens"])

    rows = [
        ("Unique SWE-bench tasks", f"{task_count:,}"),
        ("Unique repositories", f"{repository_count:,}"),
        ("Accepted-valid local trajectories", f"{len(frame):,}"),
        ("Resolved trajectories", f"{resolved_count:,}"),
        ("Valid agent failures", f"{failure_count:,}"),
        ("Double-coded TRAIN/CAL trajectories", f"{packet_count:,}"),
        (
            "Pre-adjudication raw agreement (Wilson 95% CI)",
            f"{100 * raw_agreement:.1f}% [{100 * raw_low:.1f}--{100 * raw_high:.1f}]",
        ),
        (
            "Cohen's kappa (bootstrap 95% CI)",
            f"{kappa:.3f} [{kappa_low:.3f}--{kappa_high:.3f}]",
        ),
        (
            f"Agentless normalized events (n={event_n}), median [IQR]",
            _format_interval(event_summary),
        ),
        (
            f"Total tokens per trajectory (n={token_n}), median [IQR]",
            _format_interval(token_summary),
        ),
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sample_characteristics.csv"
    tex_path = output_dir / "sample_characteristics.tex"
    pd.DataFrame(rows, columns=["statistic", "value"]).to_csv(
        csv_path, index=False, lineterminator="\n"
    )
    tex_lines = [
        r"\begin{tabularx}{\textwidth}{Xr}",
        r"\toprule",
        r"Statistic & Value \\",
        r"\midrule",
        *(
            f"{_latex_escape(statistic)} & {_latex_escape(value)} \\\\"
            for statistic, value in rows
        ),
        r"\bottomrule",
        r"\end{tabularx}",
    ]
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8", newline="\n")

    canonical_hashes = json.dumps(record_hashes, separators=(",", ":"), ensure_ascii=True)
    payload = {
        "schema_version": "tracecalib-sample-characteristics-v1",
        "status": "FINAL_ACCEPTED_LOCAL_CORE",
        "accepted_manifest": str(manifest_path),
        "accepted_manifest_sha256": _sha256(manifest_path),
        "agreement_report": str(agreement_path),
        "agreement_report_sha256": _sha256(agreement_path),
        "accepted_record_set_sha256": hashlib.sha256(
            canonical_hashes.encode("utf-8")
        ).hexdigest(),
        "counts": {
            "accepted_valid_local": len(frame),
            "tasks": task_count,
            "repositories": repository_count,
            "resolved": resolved_count,
            "valid_agent_failures": failure_count,
            "double_coded_packets": packet_count,
        },
        "normalized_event_scope": {
            "coverage_by_agent": event_coverage,
            "reported_agent": "agentless",
            "reported_n": event_n,
            "reason": (
                "normalized_event_count is recorded for Agentless accepted records and absent "
                "from mini-SWE-agent accepted run records; no zero imputation is performed"
            ),
        },
        "token_scope": "input_tokens + output_tokens for every accepted-valid local trajectory",
        "outputs": {
            "csv": str(csv_path),
            "csv_sha256": _sha256(csv_path),
            "tex": str(tex_path),
            "tex_sha256": _sha256(tex_path),
        },
    }
    provenance_path = output_dir / "sample_characteristics.provenance.json"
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
        "--agreement",
        type=Path,
        default=Path("artifacts/analysis/rq2_stage_agreement/agreement_report.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis/final_sample_characteristics"),
    )
    args = parser.parse_args()
    payload = build(args.manifest, args.run_root, args.agreement, args.output_dir)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
