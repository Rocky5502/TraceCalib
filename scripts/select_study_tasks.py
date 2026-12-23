from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from scripts.prepare_condition_manifest import _curated_candidate


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def ranked_sample(
    frame: pd.DataFrame,
    n: int,
    seed: int,
    namespace: str,
    mandatory_ids: set[str] | None = None,
) -> pd.DataFrame:
    mandatory_ids = mandatory_ids or set()
    mandatory = frame[frame["instance_id"].isin(mandatory_ids)].copy()
    if len(mandatory) != len(mandatory_ids):
        missing = sorted(mandatory_ids - set(mandatory["instance_id"]))
        raise ValueError(f"Mandatory IDs missing from {namespace}: {missing}")
    if len(mandatory) > n:
        raise ValueError(f"Mandatory IDs exceed target for {namespace}")
    candidates = frame[~frame["instance_id"].isin(mandatory_ids)].copy()
    candidates["_rank"] = candidates["instance_id"].map(
        lambda value: hashlib.sha256(f"{seed}:{namespace}:{value}".encode()).hexdigest()
    )
    selected = pd.concat(
        [mandatory, candidates.sort_values("_rank").head(n - len(mandatory)).drop(columns="_rank")]
    )
    if len(selected) != n:
        raise ValueError(f"Requested {n} rows for {namespace}, found {len(selected)}")
    return selected


def stratified_ranked_sample(
    frame: pd.DataFrame,
    n: int,
    seed: int,
    namespace: str,
    mandatory_ids: set[str],
    stratum: str = "difficulty",
) -> pd.DataFrame:
    counts = frame[stratum].value_counts().to_dict()
    raw = {key: n * value / len(frame) for key, value in counts.items()}
    targets = {key: int(value) for key, value in raw.items()}
    for key in sorted(counts, key=lambda value: (-(raw[value] - targets[value]), str(value))):
        if sum(targets.values()) >= n:
            break
        targets[key] += 1

    mandatory = frame[frame["instance_id"].isin(mandatory_ids)]
    mandatory_counts = mandatory[stratum].value_counts().to_dict()
    for key, minimum in mandatory_counts.items():
        deficit = int(minimum) - targets[key]
        if deficit <= 0:
            continue
        targets[key] += deficit
        donors = sorted(
            counts,
            key=lambda value: (targets[value] - mandatory_counts.get(value, 0), str(value)),
            reverse=True,
        )
        for donor in donors:
            removable = targets[donor] - int(mandatory_counts.get(donor, 0))
            take = min(deficit, removable)
            targets[donor] -= take
            deficit -= take
            if deficit == 0:
                break
        if deficit:
            raise ValueError(f"Cannot satisfy mandatory stratum allocation for {namespace}")

    parts: list[pd.DataFrame] = []
    for key in sorted(counts, key=str):
        cell = frame[frame[stratum].eq(key)]
        cell_mandatory = set(cell[cell["instance_id"].isin(mandatory_ids)]["instance_id"])
        parts.append(
            ranked_sample(
                cell,
                targets[key],
                seed,
                f"{namespace}:{stratum}:{key}",
                cell_mandatory,
            )
        )
    selected = pd.concat(parts, ignore_index=True)
    if len(selected) != n:
        raise ValueError(f"Stratified selection size mismatch for {namespace}")
    return selected


def rows_for_manifest(frame: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [
        "instance_id",
        "repo",
        "base_commit",
        "version",
        "difficulty",
        "partition",
    ]
    return frame[columns].sort_values(["partition", "repo", "instance_id"]).to_dict(
        orient="records"
    )


def ambiguity_eligible(frame: pd.DataFrame) -> pd.DataFrame:
    eligible: list[bool] = []
    for row in frame.itertuples(index=False):
        try:
            _curated_candidate(str(row.instance_id), str(row.problem_statement))
            eligible.append(True)
        except ValueError:
            eligible.append(False)
    return frame.loc[eligible].copy()


def proportional_minimums(
    allocations: dict[str, int], target: int, mandatory_repos: set[str]
) -> dict[str, int]:
    total = sum(int(value) for value in allocations.values())
    raw = {repo: target * int(value) / total for repo, value in allocations.items()}
    result = {repo: int(value) for repo, value in raw.items()}
    for repo in sorted(allocations, key=lambda value: (-(raw[value] - result[value]), value)):
        if sum(result.values()) >= target:
            break
        result[repo] += 1
    for repo in sorted(mandatory_repos):
        if result[repo] >= 1:
            continue
        result[repo] = 1
        donors = sorted(
            allocations,
            key=lambda value: (result[value] - (1 if value in mandatory_repos else 0), value),
            reverse=True,
        )
        for donor in donors:
            minimum = 1 if donor in mandatory_repos else 0
            if result[donor] > minimum:
                result[donor] -= 1
                break
        else:
            raise ValueError("Cannot allocate ambiguity feasibility minimums")
    if sum(result.values()) != target:
        raise ValueError("Ambiguity feasibility minimum allocation mismatch")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the repository-disjoint full study tasks")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--pilot", type=Path, default=Path("artifacts/pilot_task_manifest.json")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/task_selection.yaml")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/study_task_manifest.candidate.json")
    )
    args = parser.parse_args()

    data = pd.read_parquet(args.dataset)
    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(config["selection_seed"])
    pilot_by_repo = {row["repo"]: row["instance_id"] for row in pilot["tasks"]}

    repo_assignments: dict[str, str] = {}
    selected_parts: list[pd.DataFrame] = []
    ambiguity_targets = config["condition_subsets"]["ambiguous_specification"]
    for partition, allocations in config["partitions"].items():
        feasibility_minimums = proportional_minimums(
            allocations,
            int(ambiguity_targets[partition]),
            set(allocations),
        )
        for repo, n in allocations.items():
            if repo in repo_assignments:
                raise ValueError(f"Repository assigned twice: {repo}")
            repo_assignments[repo] = partition
            pool = data[data["repo"].eq(repo)].copy()
            mandatory = {pilot_by_repo[repo]} if config["include_all_pilot_tasks"] else set()
            eligible_pool = ambiguity_eligible(pool)
            eligible_mandatory = mandatory & set(eligible_pool["instance_id"])
            required_eligible = ranked_sample(
                eligible_pool,
                feasibility_minimums[repo],
                seed,
                f"ambiguity-feasibility:{partition}:{repo}",
                eligible_mandatory,
            )
            mandatory |= set(required_eligible["instance_id"])
            selected = stratified_ranked_sample(
                pool,
                int(n),
                seed,
                f"study:{partition}:{repo}",
                mandatory,
            )
            selected["partition"] = partition
            selected_parts.append(selected)

    selected = pd.concat(selected_parts, ignore_index=True)
    if len(selected) != 100 or selected["instance_id"].duplicated().any():
        raise ValueError("Full study selection must contain 100 unique tasks")
    observed_partition_counts = selected.groupby("partition").size().to_dict()
    partition_repos = selected.groupby("partition")["repo"].apply(set).to_dict()
    for left, left_repos in partition_repos.items():
        for right, right_repos in partition_repos.items():
            if left < right and left_repos & right_repos:
                raise ValueError(f"Repository overlap between {left} and {right}")

    subset_ids: dict[str, list[str]] = {}
    for condition, targets in config["condition_subsets"].items():
        matched_condition = targets.get("match_subset")
        if matched_condition:
            if matched_condition not in subset_ids:
                raise ValueError(f"Matched subset not yet selected: {matched_condition}")
            subset_ids[condition] = list(subset_ids[matched_condition])
            continue
        parts: list[pd.DataFrame] = []
        for partition in config["partitions"]:
            pool = selected[selected["partition"].eq(partition)]
            if condition == "ambiguous_specification":
                pool = ambiguity_eligible(pool)
            mandatory = set()
            if targets.get("include_all_pilot_tasks"):
                pilot_rows = pool["instance_id"].isin(pilot_by_repo.values())
                mandatory = set(pool.loc[pilot_rows, "instance_id"])
            parts.append(
                ranked_sample(
                    pool,
                    int(targets[partition]),
                    seed,
                    f"condition:{condition}:{partition}",
                    mandatory,
                )
            )
        subset_ids[condition] = sorted(pd.concat(parts)["instance_id"].tolist())

    api_spec = config["api_subset"]
    api_source_ids = set(subset_ids[api_spec["source_condition_subset"]])
    api_pool = selected[
        selected["partition"].eq(api_spec["partition"])
        & selected["instance_id"].isin(api_source_ids)
    ]
    api_mandatory = set()
    if api_spec["include_partition_pilot_tasks"]:
        api_mandatory = set(
            api_pool[api_pool["instance_id"].isin(pilot_by_repo.values())]["instance_id"]
        )
    api = ranked_sample(
        api_pool,
        int(api_spec["tasks"]),
        seed,
        "api:test",
        api_mandatory,
    )

    payload = {
        "schema_version": 1,
        "status": config["status"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_sha(),
        "selection_seed": seed,
        "inputs": {
            "dataset_sha256": sha256(args.dataset),
            "pilot_manifest_sha256": sha256(args.pilot),
            "selection_config_sha256": sha256(args.config),
        },
        "counts": {
            "tasks": int(len(selected)),
            "repositories": int(selected["repo"].nunique()),
            "partitions": {
                str(key): int(value) for key, value in observed_partition_counts.items()
            },
            "difficulty": {
                str(key): int(value) for key, value in selected["difficulty"].value_counts().items()
            },
        },
        "repository_assignment": repo_assignments,
        "tasks": rows_for_manifest(selected),
        "condition_subsets": subset_ids,
        "api_subset": {
            "partition": api_spec["partition"],
            "task_count": int(len(api)),
            "instance_ids": sorted(api["instance_id"].tolist()),
        },
        "guards": config["guards"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"tasks={len(selected)} partitions={observed_partition_counts} "
        f"api_subset={len(api)} status={payload['status']}"
    )


if __name__ == "__main__":
    main()
