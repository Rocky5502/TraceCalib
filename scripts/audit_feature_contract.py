from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.features import CHECKPOINTS, extract_prefix_features, read_trace

REQUIRED_BASELINE_KEYS = {
    "verbal_confidence": {"verbal_confidence"},
    "likelihood_entropy": {"mean_token_logprob", "mean_token_entropy"},
    "self_consistency": {"self_consistency"},
    "sample_disagreement": {"sample_disagreement"},
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(
    plan_path: Path, runs_root: Path, instrumentation_smoke_path: Path
) -> dict[str, Any]:
    plan = _load(plan_path)
    valid_runs = 0
    invalid_runs: list[dict[str, str]] = []
    feature_rows = 0
    feature_names: set[str] = set()
    uncertainty_counts: Counter[str] = Counter()
    agent_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()

    for cell in plan.get("cells") or []:
        run_id = str(cell["run_id"])
        run_dir = runs_root / run_id
        record_path = run_dir / "run_record.json"
        trace_path = run_dir / "normalized_trace.jsonl"
        try:
            record = _load(record_path)
            if not str(record.get("status", "")).startswith("completed_valid_"):
                continue
            events = read_trace(trace_path)
            if not events:
                raise ValueError("empty normalized trace")
            for event in events:
                uncertainty_counts.update(event.uncertainty)
            for checkpoint in CHECKPOINTS:
                features = extract_prefix_features(events, checkpoint)
                feature_names.update(features)
                feature_rows += 1
            valid_runs += 1
            agent_counts[str(record["agent_id"])] += 1
            model_counts[str(record["model_id"])] += 1
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            invalid_runs.append({"run_id": run_id, "reason": f"{type(exc).__name__}: {exc}"})

    expected_valid = int((_load(Path("artifacts/pilot_results/pilot_summary.json"))).get(
        "primary_matrix", {}
    ).get("valid_cells", 0))
    behavior_ready = (
        valid_runs == expected_valid
        and feature_rows == expected_valid * len(CHECKPOINTS)
        and not invalid_runs
    )
    smoke = (
        _load(instrumentation_smoke_path)
        if instrumentation_smoke_path.is_file()
        else {"status": "NOT_RUN"}
    )
    smoke_ready = (
        smoke.get("status") == "PASS"
        and int(smoke.get("passing_cells", 0)) == 6
        and set(smoke.get("agents") or []) == {"mini_swe_agent", "agentless"}
        and set(smoke.get("model_keys") or [])
        == {"qwen3_8b", "mistral_7b_instruct_v03", "gemma_3_12b_it"}
        and set(smoke.get("required_uncertainty_keys") or [])
        == set().union(*REQUIRED_BASELINE_KEYS.values())
    )
    passing_smoke_cells = [
        cell for cell in smoke.get("cells") or [] if cell.get("passed") is True
    ]
    smoke_key_cell_counts = Counter(
        key
        for cell in passing_smoke_cells
        for key in cell.get("observed_uncertainty_keys") or []
    )
    baseline_availability = {
        name: {
            "required_keys": sorted(keys),
            "historical_pilot_events_with_each_key": {
                key: uncertainty_counts[key] for key in sorted(keys)
            },
            "passing_smoke_cells_with_each_key": {
                key: smoke_key_cell_counts[key] for key in sorted(keys)
            },
            "available": smoke_ready
            and all(smoke_key_cell_counts[key] == 6 for key in keys),
        }
        for name, keys in REQUIRED_BASELINE_KEYS.items()
    }
    baselines_ready = smoke_ready
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "contract_id": "common_black_box_stagewise_v1",
        "status": "READY" if behavior_ready and baselines_ready else "BLOCKED_INSTRUMENTATION",
        "behavior_feature_contract_status": "READY" if behavior_ready else "INVALID",
        "baseline_instrumentation_status": "READY" if baselines_ready else "MISSING",
        "outcome_blind_validation": "PASS" if not invalid_runs else "FAIL",
        "checkpoints": list(CHECKPOINTS),
        "expected_valid_pilot_runs": expected_valid,
        "valid_pilot_runs_audited": valid_runs,
        "feature_rows": feature_rows,
        "feature_names": sorted(feature_names),
        "uncertainty_key_counts": dict(sorted(uncertainty_counts.items())),
        "required_baseline_availability": baseline_availability,
        "historical_pilot_baselines_present": all(
            all(count > 0 for count in item["historical_pilot_events_with_each_key"].values())
            for item in baseline_availability.values()
        ),
        "instrumentation_smoke": {
            "path": str(instrumentation_smoke_path),
            "status": smoke.get("status"),
            "ready": smoke_ready,
            "sha256": (
                _sha256(instrumentation_smoke_path)
                if instrumentation_smoke_path.is_file()
                else None
            ),
        },
        "agent_run_counts": dict(sorted(agent_counts.items())),
        "model_run_counts": dict(sorted(model_counts.items())),
        "invalid_runs": invalid_runs,
        "inputs": {"pilot_plan_sha256": _sha256(plan_path)},
        "publication_eligible": False,
        "note": (
            "Pilot outcomes are used only to identify valid infrastructure-complete traces; "
            "no resolution label enters feature extraction."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the frozen online feature contract")
    parser.add_argument(
        "--plan", type=Path, default=Path("artifacts/scientific_pilot_plan.json")
    )
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--instrumentation-smoke",
        type=Path,
        default=Path("artifacts/uncertainty_instrumentation_smoke.json"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/feature_contract_audit.json")
    )
    args = parser.parse_args()
    payload = audit(args.plan, args.runs_root, args.instrumentation_smoke)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
