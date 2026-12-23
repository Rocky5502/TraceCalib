"""Connect locked RQ2 human targets to frozen TRAIN/CAL feature rows.

This post-lock join is deliberately separate from annotation.  It never reads
TEST outcomes and excludes resolved trajectories from the attribution target
population, as required by the frozen RQ2 target contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def connect(
    sampling_manifest: Path,
    final_targets: Path,
    features: Path,
    outcomes: Path,
    out_dir: Path,
) -> dict:
    sampling = json.loads(sampling_manifest.read_text(encoding="utf-8"))
    records = sampling.get("records", [])
    targets = _read_jsonl(final_targets)
    if len(records) != 127 or len(targets) != 127:
        raise ValueError("RQ2 connector requires the complete 127-packet locked census")

    packet_ids = [row["packet_id"] for row in records]
    target_ids = [row["packet_id"] for row in targets]
    if len(set(packet_ids)) != 127 or len(set(target_ids)) != 127:
        raise ValueError("packet IDs must be unique")
    if set(packet_ids) != set(target_ids):
        raise ValueError("sampling and final-target packet sets differ")

    manifest_frame = pd.DataFrame(records)[
        ["packet_id", "run_id", "task_id", "repository", "partition"]
    ]
    target_frame = pd.DataFrame(targets)[
        ["packet_id", "final_stage", "resolution_source", "pre_adjudication_agreement"]
    ]
    outcome_frame = pd.read_parquet(outcomes)
    if set(outcome_frame["partition"].unique()) - {"train", "calibration"}:
        raise ValueError("outcome input contains a forbidden partition")
    if outcome_frame["run_id"].duplicated().any():
        raise ValueError("outcome input contains duplicate run IDs")

    joined = manifest_frame.merge(target_frame, on="packet_id", validate="one_to_one")
    joined = joined.merge(
        outcome_frame[["run_id", "resolved", "status"]],
        on="run_id",
        how="left",
        validate="one_to_one",
    )
    if joined["resolved"].isna().any():
        raise ValueError("one or more census runs are absent from unsealed TRAIN/CAL outcomes")
    if set(joined["partition"].unique()) - {"train", "calibration"}:
        raise ValueError("sampling manifest contains TEST or an unknown partition")

    feature_frame = pd.read_parquet(features)
    if set(feature_frame["partition"].unique()) - {"train", "calibration", "test"}:
        raise ValueError("feature input contains an unknown partition")
    final_checkpoint = feature_frame[feature_frame["checkpoint"] == 1.0].copy()
    id_columns = [
        "run_id", "partition", "condition", "agent_id", "seed", "model_id",
        "task_id", "model_revision", "repository", "checkpoint",
    ]
    value_columns = [column for column in final_checkpoint.columns if column not in id_columns + ["stage", "stage_fraction"]]
    run_features = final_checkpoint[id_columns + value_columns].drop_duplicates(subset=["run_id"])
    if run_features["run_id"].duplicated().any():
        raise ValueError("non-stage final-checkpoint features differ within a run")
    stage_features = final_checkpoint.pivot(index="run_id", columns="stage", values="stage_fraction")
    stage_features.columns = [f"stage_fraction_{stage}" for stage in stage_features.columns]
    run_features = run_features.merge(stage_features.reset_index(), on="run_id", validate="one_to_one")

    eligible = joined[joined["resolved"] == False].copy()  # noqa: E712
    labeled = eligible.merge(run_features, on="run_id", suffixes=("_target", ""), validate="one_to_one")
    if len(labeled) != len(eligible):
        raise ValueError("eligible human targets do not have one final-checkpoint feature row each")
    if set(labeled["partition"].unique()) - {"train", "calibration"}:
        raise ValueError("connected target set contains a forbidden partition")

    out_dir.mkdir(parents=True, exist_ok=True)
    target_out = out_dir / "rq2_locked_unresolved_targets.parquet"
    audit_out = out_dir / "rq2_target_connection_audit.json"
    labeled.to_parquet(target_out, index=False)

    audit = {
        "schema_version": "rq2-human-target-connection-audit-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CONNECTED_LOCKED_TRAIN_CAL_TARGETS",
        "annotation_census": len(joined),
        "resolved_excluded": int(joined["resolved"].sum()),
        "unresolved_target_count": len(labeled),
        "partition_counts": labeled["partition"].value_counts().sort_index().to_dict(),
        "label_counts": labeled["final_stage"].value_counts().sort_index().to_dict(),
        "test_outcomes_read": False,
        "test_rows_emitted": int((labeled["partition"] == "test").sum()),
        "input_hashes": {
            "sampling_manifest": _sha256(sampling_manifest),
            "final_targets": _sha256(final_targets),
            "features": _sha256(features),
            "unsealed_train_calibration_outcomes": _sha256(outcomes),
        },
        "output_hashes": {"locked_unresolved_targets": _sha256(target_out)},
    }
    audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sampling-manifest", type=Path, required=True)
    parser.add_argument("--final-targets", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    audit = connect(
        args.sampling_manifest,
        args.final_targets,
        args.features,
        args.outcomes,
        args.out_dir,
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
