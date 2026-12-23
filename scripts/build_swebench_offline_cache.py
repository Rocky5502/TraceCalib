from __future__ import annotations

import argparse
import base64
import hashlib
import json
import posixpath
import subprocess
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
from swebench.harness.constants import (
    MAP_REPO_TO_ENV_YML_PATHS,
    MAP_REPO_TO_REQS_PATHS,
    SWE_BENCH_URL_RAW,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _git_blob(image: str, commit: str, path: str) -> tuple[int, bytes]:
    completed = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "git",
            image,
            "-C",
            "/testbed",
            "show",
            f"{commit}:{path}",
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode == 0:
        return 200, completed.stdout
    return 404, b""


def _entry(
    *,
    status_code: int,
    body: bytes,
    image: str,
    image_digest: str,
    commit: str,
    path: str,
) -> dict[str, Any]:
    return {
        "status_code": status_code,
        "body_base64": base64.b64encode(body).decode("ascii"),
        "body_sha256": _sha256(body),
        "body_bytes": len(body),
        "source_image": image,
        "source_image_manifest_digest": image_digest,
        "git_object": f"{commit}:{path}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a no-network raw-file cache from verified SWE-bench images"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/pilot_task_manifest.json"))
    parser.add_argument("--images", type=Path, default=Path("artifacts/images"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/cache/swebench_raw_file_cache.json")
    )
    args = parser.parse_args()

    task_manifest = _load(args.tasks)
    task_ids = {str(row["instance_id"]) for row in task_manifest["tasks"]}
    rows = [
        row
        for row in parquet.read_table(args.dataset).to_pylist()
        if str(row["instance_id"]) in task_ids
    ]
    if len(rows) != len(task_ids) or {str(row["instance_id"]) for row in rows} != task_ids:
        raise SystemExit("Frozen dataset does not contain every selected task exactly once")

    urls: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, str]] = {}
    for row in sorted(rows, key=lambda item: str(item["instance_id"])):
        instance_id = str(row["instance_id"])
        repo = str(row["repo"])
        commit = str(row.get("environment_setup_commit") or row["base_commit"])
        image_manifest = _load(args.images / f"{instance_id}.json")
        image = str(image_manifest["local_harness_image"])
        image_digest = str(image_manifest["manifest_digest"])
        sources[instance_id] = {
            "repo": repo,
            "environment_setup_commit": commit,
            "source_image": image,
            "source_image_manifest_digest": image_digest,
        }

        candidate_paths = list(MAP_REPO_TO_REQS_PATHS.get(repo, [])) + list(
            MAP_REPO_TO_ENV_YML_PATHS.get(repo, [])
        )
        for path in dict.fromkeys(candidate_paths):
            url = posixpath.join(SWE_BENCH_URL_RAW, repo, commit, path)
            status_code, body = _git_blob(image, commit, path)
            urls[url] = _entry(
                status_code=status_code,
                body=body,
                image=image,
                image_digest=image_digest,
                commit=commit,
                path=path,
            )
            if status_code != 200 or path not in MAP_REPO_TO_REQS_PATHS.get(repo, []):
                continue
            req_dir = posixpath.dirname(path)
            for line in body.decode("utf-8", errors="strict").splitlines():
                if not line.strip().startswith("-r"):
                    continue
                relative = line[len("-r") :].strip()
                recursive_path = posixpath.normpath(posixpath.join(req_dir, relative))
                recursive_url = posixpath.join(
                    SWE_BENCH_URL_RAW, repo, commit, recursive_path
                )
                recursive_status, recursive_body = _git_blob(image, commit, recursive_path)
                urls[recursive_url] = _entry(
                    status_code=recursive_status,
                    body=recursive_body,
                    image=image,
                    image_digest=image_digest,
                    commit=commit,
                    path=recursive_path,
                )

    payload = {
        "schema_version": 1,
        "network_mode": "offline_local_image_git_objects",
        "dataset_sha256": _sha256(args.dataset.read_bytes()),
        "task_manifest_sha256": _sha256(args.tasks.read_bytes()),
        "sources": sources,
        "urls": dict(sorted(urls.items())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "url_count": len(urls),
                "cache_sha256": _sha256(args.output.read_bytes()),
                "network_mode": payload["network_mode"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
