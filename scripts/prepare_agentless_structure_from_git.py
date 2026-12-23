"""Build an Agentless structure from a verified local git object at an exact commit."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as parquet


def _run(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_id")
    parser.add_argument(
        "--source-repo",
        type=Path,
        default=Path("data/repos/agentless/astropy__astropy-13977"),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--repo-root", type=Path, default=Path("data/repos/agentless"))
    parser.add_argument(
        "--structure-root", type=Path, default=Path("data/cache/agentless_structures")
    )
    args = parser.parse_args()
    row = next(
        (
            item
            for item in parquet.read_table(
                args.dataset, columns=["instance_id", "repo", "base_commit"]
            ).to_pylist()
            if item["instance_id"] == args.instance_id
        ),
        None,
    )
    if row is None:
        raise SystemExit(f"Missing frozen dataset row: {args.instance_id}")
    source_repo = args.source_repo.resolve()
    repo_path = (args.repo_root / args.instance_id).resolve()
    structure_path = (args.structure_root / f"{args.instance_id}.json").resolve()
    if structure_path.exists():
        print(f"structure_path={structure_path}")
        return
    if not repo_path.exists():
        _run(
            [
                "git",
                "-C",
                str(source_repo),
                "worktree",
                "add",
                "--detach",
                str(repo_path),
                str(row["base_commit"]),
            ]
        )
    actual = _run(["git", "-C", str(repo_path), "rev-parse", "HEAD"])
    if actual != row["base_commit"]:
        raise SystemExit(f"Commit mismatch: {actual} != {row['base_commit']}")
    sys.path.insert(0, str(Path("external/Agentless").resolve()))
    from get_repo_structure.get_repo_structure import create_structure

    structure_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "instance_id": args.instance_id,
        "repo": row["repo"],
        "base_commit": actual,
        "source_image": None,
        "source_provenance": {
            "method": "verified_local_git_object_worktree",
            "source_repo": str(source_repo),
            "exact_commit_verified": True,
        },
        "structure": create_structure(repo_path),
    }
    structure_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"instance_id={args.instance_id}")
    print(f"base_commit={actual}")
    print(f"structure_path={structure_path}")


if __name__ == "__main__":
    main()
