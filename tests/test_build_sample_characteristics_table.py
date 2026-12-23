from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.build_sample_characteristics_table import build


def _write_record(root: Path, run_id: str, *, agent: str, events: int | None) -> None:
    path = root / run_id
    path.mkdir(parents=True)
    record = {
        "run_id": run_id,
        "status": (
            "completed_valid_success"
            if run_id == "run-1"
            else "completed_valid_agent_failure"
        ),
        "resolved": run_id == "run-1",
        "deployment": "wsl2_cuda_local_api",
        "task_id": f"owner__repo-{run_id}",
        "repository": "owner/repo",
        "agent_id": agent,
        "input_tokens": 10 if run_id == "run-1" else 20,
        "output_tokens": 2 if run_id == "run-1" else 4,
    }
    if events is not None:
        record["normalized_event_count"] = events
    (path / "run_record.json").write_text(json.dumps(record), encoding="utf-8")


def test_build_preserves_local_api_identity_and_event_missingness(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    _write_record(run_root, "run-1", agent="agentless", events=8)
    _write_record(run_root, "run-2", agent="mini_swe_agent", events=None)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "accepted_valid_run_count": 2,
                "run_ids": ["run-1", "run-2"],
            }
        ),
        encoding="utf-8",
    )
    agreement = tmp_path / "agreement.json"
    agreement.write_text(
        json.dumps(
            {
                "packet_count": 2,
                "primary_exact_agreement_count": 1,
                "primary_raw_agreement": 0.5,
                "primary_raw_agreement_wilson_95_ci": [0.1, 0.9],
                "primary_cohen_kappa": 0.25,
                "primary_cohen_kappa_bootstrap_95_ci": [0.0, 0.5],
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "output"
    payload = build(manifest, run_root, agreement, output, expected_run_count=2)
    table = pd.read_csv(output / "sample_characteristics.csv").set_index("statistic")

    assert payload["counts"]["accepted_valid_local"] == 2
    assert payload["normalized_event_scope"]["reported_n"] == 1
    assert (
        table.loc["Agentless normalized events (n=1), median [IQR]", "value"]
        == "8.0 [8.0--8.0]"
    )
    assert (
        table.loc["Total tokens per trajectory (n=2), median [IQR]", "value"]
        == "18.0 [15.0--21.0]"
    )
    latex = (output / "sample_characteristics.tex").read_text(encoding="utf-8")
    assert "wsl2_cuda_local_api" not in latex
    assert r"50.0\% [10.0--90.0]" in latex
