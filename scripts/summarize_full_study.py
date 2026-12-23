from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tracecalib.config import load_yaml
from tracecalib.reporting.contracts import load_contracts
from tracecalib.reporting.full_study import (
    collect_cells,
    final_publication_ready,
    resource_cost,
    run_accounting,
    sample_characteristics,
    sha256,
    write_table,
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_sha() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize or publish full-study accounting")
    parser.add_argument("--final", action="store_true")
    parser.add_argument(
        "--plan", type=Path, default=Path("artifacts/full_study_plan.candidate.json")
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("artifacts/protocol_freeze.candidate.json")
    )
    parser.add_argument("--run-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--task-manifest",
        type=Path,
        default=Path("artifacts/study_task_manifest.amendment02.json"),
    )
    parser.add_argument("--model-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--agent-config", type=Path, default=Path("configs/agents.yaml"))
    parser.add_argument("--out")
    parser.add_argument("--manually-labeled-failures", type=int)
    parser.add_argument("--double-coded-traces", type=int)
    parser.add_argument("--primary-stage-agreement", type=float)
    args = parser.parse_args()

    plan = _json(args.plan)
    protocol = _json(args.protocol)
    task_manifest = _json(args.task_manifest)
    model_config = load_yaml(args.model_config)
    agent_config = load_yaml(args.agent_config)
    rows = collect_cells(plan, args.run_root)
    ready = final_publication_ready(plan, protocol, rows)
    if args.final and not ready:
        raise SystemExit("Final publication refused: protocol/run completion gate is not satisfied")
    annotation_values = (
        args.manually_labeled_failures,
        args.double_coded_traces,
        args.primary_stage_agreement,
    )
    if args.final and any(value is None for value in annotation_values):
        raise SystemExit("Final publication refused: annotation/agreement inputs are incomplete")
    output = Path(args.out or ("results" if args.final else "artifacts/full_study_progress"))
    output.mkdir(parents=True, exist_ok=True)
    accounting = run_accounting(rows)
    costs = resource_cost(rows)
    characteristics = sample_characteristics(
        rows,
        manually_labeled_failures=args.manually_labeled_failures,
        double_coded_traces=args.double_coded_traces,
        primary_stage_agreement=args.primary_stage_agreement,
    )
    pd.DataFrame([row.__dict__ for row in rows]).to_csv(
        output / "full_study_cells.csv", index=False
    )
    overall = accounting.loc[accounting["condition"] == "overall"].iloc[0]
    manifest = {
        "schema_version": 1,
        "status": "FINAL_RESULTS_READY" if ready else "PROGRESS_ONLY_NOT_FOR_INFERENCE",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "analysis_commit": _git_sha(),
        "plan_sha256": sha256(args.plan),
        "protocol_sha256": sha256(args.protocol),
        "protocol_freeze_id": protocol.get("freeze_id") or protocol.get("amendment_id"),
        "task_manifest_sha256": sha256(args.task_manifest),
        "model_config_sha256": sha256(args.model_config),
        "agent_config_sha256": sha256(args.agent_config),
        "requested_cells": len(rows),
        "terminal_cells": int(overall["completed"]),
        "valid_cells": int(overall["valid"]),
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    contracts = load_contracts()
    provenance = {
        "analysis_commit": manifest["analysis_commit"],
        "run_manifest_sha256": sha256(output / "run_manifest.json"),
        "dataset_revision": (
            protocol.get("dataset_revision")
            or (task_manifest.get("inputs") or {}).get("dataset_sha256")
        ),
        "model_revision": {
            key: value.get("revision")
            for key, value in (model_config.get("local_models") or {}).items()
        },
        "agent_revision": {
            key: value.get("revision")
            for key, value in (agent_config.get("agents") or {}).items()
        },
        "protocol_freeze_id": manifest["protocol_freeze_id"],
        "generated_at_utc": manifest["generated_at_utc"],
    }
    write_table(
        accounting,
        output / "run_accounting",
        contract=contracts["run_accounting"],
        provenance=provenance,
    )
    write_table(
        characteristics,
        output / "sample_characteristics",
        contract=contracts["sample_characteristics"],
        provenance=provenance,
    )
    write_table(
        costs,
        output / "resource_cost",
        contract=contracts["resource_cost"],
        provenance=provenance,
    )
    print(f"{manifest['status']}: {output}")


if __name__ == "__main__":
    main()
