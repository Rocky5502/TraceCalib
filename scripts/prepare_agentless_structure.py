from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

import pyarrow.parquet as parquet


def _run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract one pinned SWE-bench testbed and build Agentless structure data"
    )
    parser.add_argument("instance_id")
    parser.add_argument("--image", required=True)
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

    rows = [
        row
        for row in parquet.read_table(args.dataset).to_pylist()
        if row["instance_id"] == args.instance_id
    ]
    if len(rows) != 1:
        raise SystemExit(f"Expected one frozen row for {args.instance_id}; found {len(rows)}")
    instance = rows[0]
    repo_path = args.repo_root / args.instance_id
    structure_path = args.structure_root / f"{args.instance_id}.json"
    if repo_path.exists() or structure_path.exists():
        raise SystemExit("Refusing to overwrite existing extracted repository or structure")

    args.repo_root.mkdir(parents=True, exist_ok=True)
    args.structure_root.mkdir(parents=True, exist_ok=True)
    container_name = f"tracecalib-structure-{uuid.uuid4().hex[:10]}"
    container_id = ""
    try:
        container_id = _run(
            ["docker", "create", "--name", container_name, "--network", "none", args.image]
        )
        _run(["docker", "cp", f"{container_id}:/testbed", str(repo_path)])
    finally:
        if container_id:
            subprocess.run(
                ["docker", "rm", container_id], check=False, capture_output=True, text=True
            )

    actual_commit = _run(["git", "-C", str(repo_path), "rev-parse", "HEAD"])
    if actual_commit != instance["base_commit"]:
        raise SystemExit(
            f"Extracted repository commit mismatch: {actual_commit} != {instance['base_commit']}"
        )

    agentless_root = Path("external/Agentless").resolve()
    sys.path.insert(0, str(agentless_root))
    from get_repo_structure.get_repo_structure import create_structure

    payload = {
        "instance_id": args.instance_id,
        "repo": instance["repo"],
        "base_commit": instance["base_commit"],
        "source_image": args.image,
        "structure": create_structure(repo_path),
    }
    structure_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"instance_id={args.instance_id}")
    print(f"base_commit={actual_commit}")
    print(f"repo_path={repo_path}")
    print(f"structure_path={structure_path}")


if __name__ == "__main__":
    main()
