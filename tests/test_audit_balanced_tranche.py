from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_balanced_tranche import _gpu_observations, _gpu_samples, _load, audit


def test_json_loader_accepts_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "powershell.json"
    path.write_text(json.dumps({"status": "RUNNING"}), encoding="utf-8-sig")

    assert _load(path) == {"status": "RUNNING"}


def test_gpu_samples_parse_model_assignments() -> None:
    assert _gpu_samples(["qwen3_8b=10372", "gemma_3_12b_it=12632"]) == {
        "qwen3_8b": 10372,
        "gemma_3_12b_it": 12632,
    }


def test_gpu_samples_reject_invalid_value() -> None:
    try:
        _gpu_samples(["qwen3_8b=0"])
    except ValueError as exc:
        assert "POSITIVE_MIB" in str(exc)
    else:
        raise AssertionError("invalid GPU sample was accepted")


def test_periodic_gpu_observations_report_sampled_maximum(tmp_path: Path) -> None:
    path = tmp_path / "gpu.csv"
    path.write_text(
        "sampled_at_utc,gpu_name,memory_total_mib,memory_used_mib,temperature_c,utilization_percent\n"
        "2026-01-01T00:00:00Z,GPU,16000,1000,40,10\n"
        "2026-01-01T00:00:30Z,GPU,16000,12000,60,90\n",
        encoding="utf-8",
    )

    result = _gpu_observations(path)

    assert result["sample_count"] == 2
    assert result["memory_used_mib"]["maximum"] == 12000
    assert "sampled maximum" in result["interpretation"]


def test_runtime_by_pair_is_reported_for_frozen_front(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    runs = tmp_path / "runs"
    runs.mkdir()
    cells = [
        {
            "run_id": f"run-{index}",
            "instance_id": "repo__issue-1",
            "model_key": "qwen3_8b",
            "agent_id": "agentless",
            "condition": "clean",
        }
        for index in range(18)
    ]
    plan.write_text(
        json.dumps(
            {
                "tranche_id": "swebench-core-v1.5-amendment-01-tranche-02",
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )

    result = audit(plan, runs)

    assert result["runtime_storage"]["runtime_by_model_agent"][
        "qwen3_8b::agentless"
    ]["cells"] == 18


def test_tranche_plan_records_exact_run_ids(tmp_path: Path) -> None:
    plan = {
        "cells": [{"run_id": "run-1"}],
        "tranche_selection": {"run_ids": ["run-1"]},
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["tranche_selection"]["run_ids"] == ["run-1"]


def test_amendment_tranche_02_uses_frozen_front_18_when_index_is_absent(
    tmp_path: Path,
) -> None:
    plan = tmp_path / "plan.json"
    cells = [
        {
            "run_id": f"run-{index}",
            "instance_id": "repo__issue-1",
            "model_key": "qwen3_8b",
            "agent_id": "agentless",
            "condition": "clean",
        }
        for index in range(20)
    ]
    plan.write_text(
        json.dumps(
            {
                "tranche_id": "swebench-core-v1.5-amendment-01-tranche-02",
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "runs").mkdir()

    result = audit(plan, tmp_path / "runs")

    assert result["accounting"]["requested"] == 18
    assert result["selection_source"] == "frozen_tranche_02_front_18"
