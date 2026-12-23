"""Build the final RQ1 checkpoint table from immutable sealed-TEST metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tracecalib.reporting.contracts import load_contracts
from tracecalib.reporting.full_study import write_table

CHECKPOINTS = (0.25, 0.50, 0.75, 1.00)
METHOD_ORDER = (
    "sample_disagreement",
    "token_likelihood_entropy",
    "self_consistency",
    "trajectory_statistics",
    "scalar_temporal_model",
    "verbal_confidence",
    "tracecalib_se",
)
DISPLAY = {
    "sample_disagreement": "Sample disagreement",
    "token_likelihood_entropy": "Likelihood entropy",
    "self_consistency": "Self-consistency",
    "trajectory_statistics": "Trajectory statistics",
    "scalar_temporal_model": "Scalar temporal model",
    "verbal_confidence": "Verbalized confidence",
    "tracecalib_se": r"\method",
}
UNAVAILABLE = ("alert_precision", "median_lead_steps", "median_lead_minutes")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(metrics: pd.DataFrame, audit: dict[str, Any]) -> pd.DataFrame:
    if audit.get("status") != "SEALED_TEST_EVALUATED_ONCE":
        raise ValueError("sealed TEST audit is not terminal")
    required = {"method", "checkpoint", "n", "auroc", "auprc", "brier", "ece"}
    missing = sorted(required.difference(metrics.columns))
    if missing:
        raise ValueError(f"sealed metrics missing columns: {missing}")
    selected = metrics.loc[
        metrics["method"].isin(METHOD_ORDER)
        & metrics["checkpoint"].astype(float).isin(CHECKPOINTS)
    ].copy()
    expected = len(METHOD_ORDER) * len(CHECKPOINTS)
    if len(selected) != expected or selected.duplicated(["method", "checkpoint"]).any():
        raise ValueError(f"expected {expected} unique method-checkpoint rows")
    if set(selected["method"]) != set(METHOD_ORDER):
        raise ValueError("sealed metrics do not contain the seven frozen methods")
    if set(selected["checkpoint"].astype(float)) != set(CHECKPOINTS):
        raise ValueError("sealed metrics do not contain all four frozen checkpoints")
    if not selected["n"].eq(int(audit["test_runs"])).all():
        raise ValueError("checkpoint census does not match the sealed TEST audit")
    for column in ("auroc", "auprc", "brier", "ece"):
        values = pd.to_numeric(selected[column], errors="coerce")
        if not np.isfinite(values).all() or not values.between(0.0, 1.0).all():
            raise ValueError(f"{column} must be finite and in [0,1]")
    return selected.sort_values(["method", "checkpoint"]).reset_index(drop=True)


def contract_frame(selected: pd.DataFrame) -> pd.DataFrame:
    frame = selected[["method", "checkpoint", "auroc", "auprc", "brier", "ece"]].copy()
    for column in UNAVAILABLE:
        frame[column] = pd.NA
    return frame


def compact_frame(selected: pd.DataFrame) -> pd.DataFrame:
    auroc = selected.pivot(index="method", columns="checkpoint", values="auroc")
    ece_50 = selected.loc[np.isclose(selected["checkpoint"], 0.50)].set_index("method")["ece"]
    rows = []
    for method in METHOD_ORDER:
        rows.append(
            {
                "method": method,
                "display": DISPLAY[method],
                "auroc_25": float(auroc.loc[method, 0.25]),
                "auroc_50": float(auroc.loc[method, 0.50]),
                "auroc_75": float(auroc.loc[method, 0.75]),
                "auroc_100": float(auroc.loc[method, 1.00]),
                "ece_50": float(ece_50.loc[method]),
                "n": int(selected.loc[selected["method"] == method, "n"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def render_latex(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{tabularx}{\textwidth}{Xrrrrr}",
        r"\toprule",
        r"Method & \makecell{AUROC\\@25\%} & \makecell{AUROC\\@50\%} & "
        r"\makecell{AUROC\\@75\%} & \makecell{AUROC\\@100\%} & "
        r"\makecell{ECE\\@50\%} \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            f"{row.display} & {row.auroc_25:.3f} & {row.auroc_50:.3f} & "
            f"{row.auroc_75:.3f} & {row.auroc_100:.3f} & {row.ece_50:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(
    metrics_path: Path,
    audit_path: Path,
    source_provenance_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    metrics = pd.read_csv(metrics_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    source_provenance = json.loads(source_provenance_path.read_text(encoding="utf-8"))
    selected = validate(metrics, audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(UTC).isoformat()
    provenance = {
        key: source_provenance[key]
        for key in (
            "analysis_commit",
            "run_manifest_sha256",
            "dataset_revision",
            "model_revision",
            "agent_revision",
            "protocol_freeze_id",
        )
    }
    provenance["generated_at_utc"] = generated_at
    write_table(
        contract_frame(selected),
        out_dir / "early_warning",
        contract=load_contracts()["early_warning"],
        provenance=provenance,
    )
    compact = compact_frame(selected)
    compact_path = out_dir / "rq1_early_warning_compact.csv"
    compact.to_csv(compact_path, index=False, lineterminator="\n")
    latex_path = out_dir / "rq1_early_warning.tex"
    render_latex(compact, latex_path)
    spec = {
        "claim": (
            "Verbalized confidence leads descriptively through 75% progress; "
            "TraceCalib-SE leads only at 100%."
        ),
        "visual_form": "exact-value table",
        "source": str(metrics_path),
        "population": {
            "test_runs": int(audit["test_runs"]),
            "repositories": int(audit["test_repositories"]),
        },
        "metrics": {"AUROC": "higher is better", "ECE": "lower is better"},
        "method_order": list(METHOD_ORDER),
        "checkpoints": list(CHECKPOINTS),
        "precision": 3,
        "unavailable": list(UNAVAILABLE),
        "target": "ACM double-column manuscript table",
        "uncertainty": (
            "Repository-bootstrap intervals remain in the signed source and Figure 5; "
            "omitted from this compact lookup table."
        ),
    }
    spec_path = out_dir / "rq1_early_warning_table.visual_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "tracecalib-rq1-early-warning-table-v1",
        "status": "FINAL_SOURCE_BACKED",
        "generated_at_utc": generated_at,
        "source_sha256": {
            str(metrics_path): sha256(metrics_path),
            str(audit_path): sha256(audit_path),
            str(source_provenance_path): sha256(source_provenance_path),
        },
        "output_sha256": {
            str(compact_path): sha256(compact_path),
            str(latex_path): sha256(latex_path),
            str(spec_path): sha256(spec_path),
        },
        "test_runs": int(audit["test_runs"]),
        "methods": len(METHOD_ORDER),
        "checkpoints": len(CHECKPOINTS),
        "unavailable_operating_point_fields": list(UNAVAILABLE),
        "source_provenance": provenance,
    }
    manifest_path = out_dir / "rq1_early_warning_table.provenance.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.metrics, args.audit, args.source_provenance, args.out_dir),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
