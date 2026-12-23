import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import launch_rq5_siliconflow_tranche as launcher
from scripts.rq5_siliconflow_agent_wiring import MANIFEST, STATE
from scripts.rq5_siliconflow_harness_gate import IDENTITY
from tracecalib.instrumentation.schema import TraceEvent

ROOT = Path(__file__).resolve().parents[1]
PLAN_SHA = "fixture-preparation"


def inputs() -> tuple[dict, dict]:
    manifest = json.loads((ROOT / MANIFEST).read_bytes())
    return manifest, {
        "tranche_sha256": "fixture-frozen-manifest",
        "image_id": "pinned",
        "distribution": "fixture",
        "commands": [
            {"run_id": cell["run_id"], "wsl_argv": ["fixture-agent"]} for cell in manifest["cells"]
        ],
    }


def test_launcher_claim_blocks_duplicates_and_preserves_uncertainty(tmp_path: Path, monkeypatch):
    manifest, plan = inputs()
    cell = manifest["cells"][0]
    image = tmp_path / "artifacts/images" / f"{cell['instance_id']}.json"
    image.parent.mkdir(parents=True)
    image.write_text(
        json.dumps(
            {
                "manifest_digest": plan["image_id"],
                "local_harness_image": "fixture-cached-image",
            }
        )
    )
    commands = []

    def mock(argv, **_kwargs):
        commands.append(argv)
        return SimpleNamespace(stdout="pinned\n", returncode=0)

    monkeypatch.setattr(launcher, "_wsl_path", lambda path: str(path))
    monkeypatch.setattr(launcher, "verify_model_catalog", lambda *_: None)
    monkeypatch.setattr(launcher.subprocess, "run", mock)
    launcher.execute_one(tmp_path, manifest, plan, PLAN_SHA)
    assert len(commands) == 3
    assert "fixture-agent" in commands[1]
    assert "scripts.run_rq5_siliconflow_offline_harness" in commands[2]
    assert launcher.audit(tmp_path / STATE, manifest, plan, PLAN_SHA)["dispositions"] == {
        "UNRECONCILED_ATTEMPT": 1,
        "PENDING": 17,
    }
    with pytest.raises(ValueError, match="STOP_AND_PRESERVE"):
        launcher.execute_one(tmp_path, manifest, plan, PLAN_SHA)
    assert len(commands) == 3


def test_transport_failure_stays_out_of_outcomes(tmp_path: Path) -> None:
    manifest, plan = inputs()
    cell = manifest["cells"][0]
    claimed = tmp_path / "claims" / cell["run_id"]
    claimed.mkdir(parents=True)
    (claimed / "claim.json").write_text(
        json.dumps(
            {
                "run_id": cell["run_id"],
                "plan_sha256": PLAN_SHA,
            }
        )
    )
    with closing(sqlite3.connect(tmp_path / "budget.sqlite")) as db, db:
        db.execute("CREATE TABLE contract (id INTEGER, digest TEXT)")
        db.execute("INSERT INTO contract VALUES (1, ?)", (plan["tranche_sha256"],))
        db.execute(
            """CREATE TABLE attempts (id INTEGER, run_id TEXT, status TEXT, model TEXT,
               returned_model TEXT, reserved_micros INTEGER, estimated_micros INTEGER)"""
        )
        db.execute(
            "INSERT INTO attempts VALUES (1, ?, 'provider_http_failure', ?, NULL, 9000000, NULL)",
            (cell["run_id"], cell["model_id"]),
        )
    result = launcher.audit(tmp_path, manifest, plan, PLAN_SHA)
    assert result["status"] == "STOP_AND_PRESERVE"
    assert result["scored"] == 0
    assert result["dispositions"] == {"PROVIDER_OR_TRANSPORT_STOP": 1, "PENDING": 17}
    assert result["spent_or_reserved_micros_cny"] == 9_000_000


def test_unclaimed_run_artifact_blocks_entire_tranche(tmp_path: Path) -> None:
    manifest, plan = inputs()
    (tmp_path / "runs" / manifest["cells"][0]["run_id"]).mkdir(parents=True)
    result = launcher.audit(tmp_path, manifest, plan, PLAN_SHA)
    assert result["status"] == "STOP_AND_PRESERVE"
    assert result["scored"] == 0


def test_scored_receipt_binds_inputs_and_outcome(tmp_path: Path) -> None:
    manifest, plan = inputs()
    cell = manifest["cells"][0]
    identity = {key: cell[field] for key, field in IDENTITY.items()}
    record = identity | {
        "status": "completed_valid_agent_failure",
        "runner_scope": "rq5_siliconflow",
        "provider": "siliconflow/deepseek",
        "test_outcomes_read": False,
        "private_secret_scan_pass": True,
        "api_call_count": 5,
        "benchmark_version": "fixture",
        "dataset_revision": "fixture",
        "agent_revision": "fixture",
        "deployment": "fixture",
        "seed": 1,
        "requested_at_utc": datetime.now(UTC).isoformat(),
    }

    def event(progress: float, probe: bool) -> TraceEvent:
        return TraceEvent(
            agent_id=cell["agent"],
            task_id=cell["instance_id"],
            run_id=cell["run_id"],
            model_id=cell["model_id"],
            provider=record["provider"],
            stage="other",
            step_id=0,
            progress=progress,
            model_response_ref="sha256:fixture",
            event_type="uncertainty_probe" if probe else "response",
            uncertainty={"verbal_confidence": 0.5} if probe else {},
        )

    digest = {
        "run_id": cell["run_id"],
        "instance_id": cell["instance_id"],
        "container_network": "none",
        "container_image_id": plan["image_id"],
        "tranche_sha256": plan["tranche_sha256"],
        "prepared_plan_sha256": PLAN_SHA,
        "harness_input_sha256": launcher.HARNESS_INPUTS,
        "disposition": "SCORED_UNRESOLVED",
        "input_record_sha256": launcher.write_json(tmp_path / "run_record.json", record),
        "input_prediction_sha256": launcher.write_json(
            tmp_path / "prediction.json",
            [
                {
                    "instance_id": cell["instance_id"],
                    "model_name_or_path": cell["model_id"],
                    "model_patch": "",
                }
            ],
        ),
    }
    trace = tmp_path / "normalized_trace.jsonl"
    traced = [event(0.1, False)] + [event(x, True) for x in (0.25, 0.5, 0.75, 1)]
    trace.write_text("\n".join(row.model_dump_json() for row in traced))
    digest["input_trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
    eval_dir = tmp_path / "siliconflow_evaluation"
    eval_dir.mkdir()
    report_path = eval_dir / f"{cell['model_id'].replace('/', '__')}.{cell['run_id']}.json"
    digest["report_sha256"] = launcher.write_json(
        report_path,
        {
            "submitted_ids": [cell["instance_id"]],
            "empty_patch_ids": [cell["instance_id"]],
        },
    )
    launcher.write_json(eval_dir / "receipt.json", digest)
    args = (cell, tmp_path, plan["tranche_sha256"], PLAN_SHA, plan["image_id"], 5)
    assert launcher.scored_receipt(*args) == "SCORED_UNRESOLVED"
    trace.write_text("")
    with pytest.raises(ValueError, match="SHA-256"):
        launcher.scored_receipt(*args)
