"""Screen V2 Python task identifiers for exposure in checked TraceCalib artifacts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyarrow.parquet as pq

ROOT = Path("artifacts")
SCOPE = ROOT / "protocol_amendments/rq3-swebench-pro-v2-scope-approved.json"
FEATURES = ROOT / "analysis/accepted_valid_966/rq1_checkpoint_features.parquet"
ACCEPTED = ROOT / "analysis/accepted_valid_966/accepted_run_manifest.json"
MANIFESTS = (
    ROOT / "full_study_run_manifest.amendment02.json",
    ROOT / "frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.smoke-passed.v1.json",
    ROOT / "frozen/rq5_siliconflow_tranche01.json",
    ROOT / "protocol_amendments/rq5-llama31-mini-swe-restricted-v2.candidate.json",
)
COLUMNS = ["instance_id", "base_commit", "repo", "repo_language", "docker_image"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit() -> dict:
    scope = json.loads(SCOPE.read_bytes())
    revision = scope["dataset_revision"]
    url = (
        f"https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/resolve/{revision}"
        "/data/default/test-00000-of-00001.parquet"
    )
    response = httpx.get(url, follow_redirects=True, timeout=22)
    response.raise_for_status()
    data = response.content
    if len(data) != 6_511_689:
        raise ValueError("Unexpected pinned V2 Parquet size")
    rows = pq.read_table(io.BytesIO(data), columns=COLUMNS).to_pylist()
    excluded = scope["feasibility_fixture"]["instance_id"]
    remaining = [
        row for row in rows if row["repo_language"] == "python" and row["instance_id"] != excluded
    ]
    if len(rows) != 642 or len({row["instance_id"] for row in remaining}) != 236:
        raise ValueError("Unexpected task census")

    runs = {item.name.casefold() for item in (ROOT / "runs").iterdir() if item.is_dir()}
    runs.update(run.casefold() for run in json.loads(ACCEPTED.read_bytes())["run_ids"])
    prior_ids = set()
    receipts = {}
    for path in MANIFESTS:
        task_ids = {row["instance_id"].casefold() for row in json.loads(path.read_bytes())["cells"]}
        if not task_ids:
            raise ValueError(f"No task IDs recovered from {path}")
        prior_ids.update(task_ids)
        receipts[path.as_posix()] = {"task_id_count": len(task_ids), "sha256": sha(path)}
    core = pq.read_table(FEATURES, columns=["repository"]).to_pylist()
    core_repos = {row["repository"].casefold() for row in core}
    repository_overlap = sorted(core_repos & {row["repo"].casefold() for row in remaining})
    overlap = sorted(
        row["instance_id"] for row in remaining
        if row["instance_id"].casefold() in prior_ids
        or any(row["instance_id"].casefold() in run_id for run_id in runs)
    )
    return {
        "status": "REVIEW_MATCHES" if overlap or repository_overlap else "NO_LOCAL_MATCHES_FOUND",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "dataset_revision": revision,
        "dataset_parquet_sha256": hashlib.sha256(data).hexdigest(),
        "dataset_projected_columns": COLUMNS,
        "excluded_preflight_fixture": excluded,
        "python_candidates": dict(sorted(Counter(row["repo"] for row in remaining).items())),
        "manifests": receipts,
        "accepted_manifest_sha256": sha(ACCEPTED),
        "repository_projection_source_sha256": sha(FEATURES),
        "run_identifier_count": len(runs),
        "core_repository_count": len(core_repos),
        "matching_task_ids": overlap,
        "matching_core_repositories": repository_overlap,
        "model_training_exposure": "unknown",
        "outcomes_or_gold_read": False,
        "selection_frozen": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(result["status"])


if __name__ == "__main__":
    main()
