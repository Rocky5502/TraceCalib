from pathlib import Path

from scripts.plan_remaining_train_cal_tranche import load, sha256
from tracecalib.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]


def test_t08_plan_is_complete_matrix_with_frozen_selection_prefix() -> None:
    plan_path = ROOT / "artifacts/full_study_tranche_08_amendment04_plan.json"
    preflight = load(ROOT / "artifacts/full_study_tranche_08_amendment04_preflight.json")
    plan = load(plan_path)
    selected = plan["cells"][:90]

    assert plan["status"] == "READY"
    assert len(plan["cells"]) == 1440
    assert len({row["run_id"] for row in plan["cells"]}) == 1440
    assert [row["run_id"] for row in selected] == plan["tranche_selection"]["run_ids"]
    assert {row["condition"] for row in selected} == {"clean"}
    assert preflight["status"] == "PASS_NOT_LAUNCHED"
    assert preflight["complete_matrix_cells"] == 1440
    assert preflight["selected_cells_are_prefix"] is True
    assert preflight["checks"]["test_cells"] == 0
    assert preflight["plan_sha256"] == sha256(plan_path)


def test_api_manifest_is_fail_closed_until_provider_verification() -> None:
    manifest = load_yaml(ROOT / "configs/api_models.yaml")

    assert manifest["status"] == "DRAFT_NO_BILLABLE_RUNS"
    assert manifest["secret_policy"]["source"] == "local_environment_only"
    assert manifest["secret_policy"]["exposed_credentials_permitted"] is False
    assert all(model["enabled"] is False for model in manifest["models"])
    assert all(model["version"] == "pending_provider_verification" for model in manifest["models"])
