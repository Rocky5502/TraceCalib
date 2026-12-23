from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select(frame: pd.DataFrame, count: int, minimum_repositories: int, seed: int) -> pd.DataFrame:
    repositories = sorted(frame["repo"].unique())
    if len(repositories) < minimum_repositories:
        raise ValueError("dataset does not contain enough repositories")
    rng = random.Random(seed)
    shuffled: dict[str, list[int]] = {}
    for repository in repositories:
        indices = frame.index[frame["repo"] == repository].tolist()
        rng.shuffle(indices)
        shuffled[repository] = indices
    rng.shuffle(repositories)
    selected: list[int] = []
    while len(selected) < count:
        progressed = False
        for repository in repositories:
            if shuffled[repository] and len(selected) < count:
                selected.append(shuffled[repository].pop())
                progressed = True
        if not progressed:
            break
    if len(selected) != count:
        raise ValueError(f"requested {count} tasks but selected {len(selected)}")
    result = frame.loc[selected, ["instance_id", "repo", "base_commit", "version"]].copy()
    if result["repo"].nunique() < minimum_repositories:
        raise ValueError("selection failed minimum repository requirement")
    return result.sort_values(["repo", "instance_id"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--minimum-repositories", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--write", type=Path, default=Path("artifacts/pilot_task_manifest.json"))
    args = parser.parse_args()
    frame = pd.read_parquet(args.dataset)
    tasks = select(frame, args.count, args.minimum_repositories, args.seed)
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "PILOT_CANDIDATE_NOT_PROTOCOL_FREEZE",
        "dataset_sha256": sha256(args.dataset),
        "selection_seed": args.seed,
        "task_count": len(tasks),
        "repository_count": int(tasks["repo"].nunique()),
        "tasks": tasks.to_dict(orient="records"),
    }
    args.write.parent.mkdir(parents=True, exist_ok=True)
    args.write.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(tasks)} pilot candidates across {payload['repository_count']} repositories")


if __name__ == "__main__":
    main()
