"""Render publication artifacts from the immutable one-time RQ1 TEST outputs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tracecalib.reporting.contracts import load_contracts
from tracecalib.reporting.full_study import write_table


def render(metrics_path: Path, audit_path: Path, out_dir: Path, provenance: dict) -> dict:
    metrics = pd.read_csv(metrics_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "SEALED_TEST_EVALUATED_ONCE":
        raise ValueError("sealed TEST audit is not terminal")
    final = metrics[metrics["checkpoint"].astype(float) == 1.0].copy()
    if len(final) != 7 or final["method"].duplicated().any():
        raise ValueError("expected exactly seven final-checkpoint method rows")
    contracts = load_contracts()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(
        final,
        out_dir / "failure_prediction",
        contract=contracts["failure_prediction"],
        provenance=provenance,
    )
    best_each = metrics.loc[metrics.groupby("checkpoint")["auroc"].idxmax()].sort_values("checkpoint")
    best_final = final.sort_values("auroc", ascending=False).iloc[0]
    lines = [
        "# RQ1 sealed TEST results",
        "",
        f"One-time TEST evaluation: **{audit['status']}**.",
        f"Accepted TEST runs: **{audit['test_runs']}** across **{audit['test_tasks']}** tasks and **{audit['test_repositories']}** repositories; resolved: **{audit['resolved']}**, valid agent failures: **{audit['valid_agent_failures']}**.",
        "",
        "## Final checkpoint",
        "",
        "| Method | AUROC (repository-bootstrap 95% CI) | AUPRC | Brier | NLL | ECE | ACE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in final.sort_values("auroc", ascending=False).iterrows():
        lines.append(
            f"| {row['method']} | {row['auroc']:.3f} ({row['auroc_lower']:.3f}--{row['auroc_upper']:.3f}) | "
            f"{row['auprc']:.3f} | {row['brier']:.3f} | {row['nll']:.3f} | {row['ece']:.3f} | {row['ace']:.3f} |"
        )
    lines.extend([
        "",
        f"The highest final-checkpoint AUROC is `{best_final['method']}` at {best_final['auroc']:.3f} "
        f"(repository-bootstrap 95% CI {best_final['auroc_lower']:.3f}--{best_final['auroc_upper']:.3f}).",
        "Because 138/143 accepted TEST runs are failures, AUPRC is interpreted alongside AUROC, Brier, NLL, and calibration rather than alone.",
        "No pairwise superiority claim is made by this descriptive table; prespecified paired comparisons and multiplicity control remain separate analyses.",
        "",
        "## Best AUROC observed at each checkpoint",
        "",
        "| Checkpoint | Method | AUROC (95% CI) | ECE |",
        "|---:|---|---:|---:|",
    ])
    for _, row in best_each.iterrows():
        lines.append(
            f"| {row['checkpoint']:.2f} | {row['method']} | {row['auroc']:.3f} ({row['auroc_lower']:.3f}--{row['auroc_upper']:.3f}) | {row['ece']:.3f} |"
        )
    report_path = out_dir / "RQ1_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"status": "RENDERED", "methods": len(final), "report": str(report_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--analysis-commit", required=True)
    parser.add_argument("--run-manifest-sha256", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--agent-revision", required=True)
    parser.add_argument("--protocol-freeze-id", required=True)
    args = parser.parse_args()
    provenance = {
        "analysis_commit": args.analysis_commit,
        "run_manifest_sha256": args.run_manifest_sha256,
        "dataset_revision": args.dataset_revision,
        "model_revision": args.model_revision,
        "agent_revision": args.agent_revision,
        "protocol_freeze_id": args.protocol_freeze_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(render(args.metrics, args.audit, args.out_dir, provenance)))


if __name__ == "__main__":
    main()
