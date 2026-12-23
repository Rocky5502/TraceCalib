"""Replay the amended action parser on frozen TRAIN Mini-SWE transcripts only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet

from tracecalib.control.rq3_action_recovery import single_action

FEATURES = Path("artifacts/rq3/calibration_features.outcome_free.966.parquet")
FEATURES_SHA256 = "e51c37d3ba8068d2353ae509f6deadd8325edf44a6fd28f2e2e4c9d5eb33720b"
ACCEPTED = Path("artifacts/analysis/accepted_valid_966/accepted_run_manifest.json")
ACCEPTED_SHA256 = "8f70beeadf8d3ed8ea863e18019bc4fe40205edb4ba93d91730730f12f5cf584"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(repo: Path) -> dict:
    if digest((repo / FEATURES).read_bytes()) != FEATURES_SHA256:
        raise ValueError("frozen TRAIN/CAL feature census differs")
    accepted_bytes = (repo / ACCEPTED).read_bytes()
    if digest(accepted_bytes) != ACCEPTED_SHA256:
        raise ValueError("frozen accepted run manifest differs")
    accepted = set(json.loads(accepted_bytes)["run_ids"])
    rows = parquet.read_table(
        repo / FEATURES,
        columns=["run_id", "model_id", "repository", "partition", "agent_id"],
        filters=[("partition", "=", "train"), ("agent_id", "=", "mini_swe_agent")],
    ).to_pylist()
    if not rows or any(
        row["partition"] != "train" or row["run_id"] not in accepted for row in rows
    ):
        raise ValueError("replay cohort must be accepted TRAIN only")
    selected = {}
    for row in sorted(rows, key=lambda row: digest(row["run_id"].encode())):
        selected.setdefault((row["model_id"], row["repository"]), row)

    results = []
    for (model, repository), row in sorted(selected.items()):
        native = repo / "artifacts/runs" / row["run_id"] / "native_trajectory.json"
        raw = native.read_bytes()
        messages = json.loads(raw.decode("utf-8-sig"))["messages"]
        comparable = matched = rejected = disagreement = 0
        for msg in messages:
            commands = (msg.get("extra") or {}).get("actions", [])
            if msg.get("role") != "assistant" or len(commands) != 1:
                continue
            expected = commands[0]["command"].strip()
            parsed = single_action(msg["content"])
            comparable += 1
            matched += parsed == expected
            rejected += parsed is None
            disagreement += parsed is not None and parsed != expected
        results.append({
            "model_id": model, "repository": repository, "run_id": row["run_id"],
            "native_trajectory_sha256": digest(raw), "recorded_single_actions": comparable,
            "exact_matches": matched, "rejected": rejected, "changed_commands": disagreement,
        })
    changed = sum(row["changed_commands"] for row in results)
    rejected = sum(row["rejected"] for row in results)
    total = sum(row["recorded_single_actions"] for row in results)
    return {
        "status": "PASS_OFFLINE" if total and not (changed or rejected) else "REVIEW_REJECTIONS",
        "selection": "lowest SHA256(run_id) per frozen TRAIN Mini-SWE model/repository pair",
        "partition": "train",
        "original_calibration_smoke_fixture_reused": False,
        "test_or_outcome_values_opened": False,
        "model_or_tool_calls": 0,
        "features_sha256": FEATURES_SHA256,
        "accepted_manifest_sha256": ACCEPTED_SHA256,
        "trajectories": len(results),
        "recorded_single_actions": total,
        "exact_matches": sum(row["exact_matches"] for row in results),
        "rejected": rejected,
        "changed_commands": changed,
        "rows": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.repo)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
