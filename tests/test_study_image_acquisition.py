from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_study_image_acquisition import validate


def test_validate_accepts_matching_artifact_and_docker_tag(tmp_path: Path) -> None:
    feasibility = {
        "rows": [
            {
                "instance_id": "owner__repo-1",
                "source_image": "ghcr.io/example:latest",
                "manifest_digest": "sha256:" + "a" * 64,
                "compressed_content_bytes": 12,
            }
        ]
    }
    artifact = {
        "instance_id": "owner__repo-1",
        "source_image": "ghcr.io/example:latest",
        "manifest_digest": "sha256:" + "a" * 64,
        "compressed_content_bytes": 12,
        "local_harness_image": "local/example:latest",
        "content": [{"size": 5}, {"size": 7}],
    }
    (tmp_path / "owner__repo-1.json").write_text(json.dumps(artifact), encoding="utf-8")
    result = validate(feasibility, tmp_path, {"local/example:latest"})
    assert result["passed"]
    assert result["docker_tags_verified"] == 1


def test_validate_rejects_missing_artifact(tmp_path: Path) -> None:
    feasibility = {
        "rows": [
            {
                "instance_id": "owner__repo-1",
                "source_image": "source",
                "manifest_digest": "sha256:" + "a" * 64,
                "compressed_content_bytes": 12,
            }
        ]
    }
    result = validate(feasibility, tmp_path, set())
    assert not result["passed"]
    assert result["errors"] == ["missing artifact: owner__repo-1"]
