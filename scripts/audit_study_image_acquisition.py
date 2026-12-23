from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def docker_tags(distribution: str) -> set[str]:
    completed = subprocess.run(
        [
            "wsl.exe",
            "-d",
            distribution,
            "--",
            "docker",
            "image",
            "ls",
            "--format",
            "{{.Repository}}:{{.Tag}}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return {line.strip() for line in completed.stdout.splitlines() if line.strip()}


def validate(
    feasibility: dict[str, Any], artifact_root: Path, available_tags: set[str] | None
) -> dict[str, Any]:
    rows = {str(row["instance_id"]): row for row in feasibility["rows"]}
    artifact_paths = {path.stem: path for path in artifact_root.glob("*.json")}
    errors: list[str] = []
    total_content_bytes = 0
    docker_verified = 0
    for instance_id, row in sorted(rows.items()):
        path = artifact_paths.get(instance_id)
        if path is None:
            errors.append(f"missing artifact: {instance_id}")
            continue
        artifact = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "instance_id": instance_id,
            "source_image": row["source_image"],
            "manifest_digest": row["manifest_digest"],
            "compressed_content_bytes": row["compressed_content_bytes"],
        }
        for key, value in expected.items():
            if artifact.get(key) != value:
                errors.append(f"{instance_id}: {key} mismatch")
        descriptor_bytes = sum(int(item["size"]) for item in artifact.get("content", []))
        if descriptor_bytes != int(row["compressed_content_bytes"]):
            errors.append(f"{instance_id}: descriptor byte total mismatch")
        total_content_bytes += descriptor_bytes
        tag = str(artifact.get("local_harness_image", ""))
        if available_tags is not None:
            if tag not in available_tags:
                errors.append(f"{instance_id}: local Docker tag missing")
            else:
                docker_verified += 1

    extras = sorted(set(artifact_paths).difference(rows))
    if extras:
        errors.append(f"unexpected artifact IDs: {extras}")
    return {
        "expected_images": len(rows),
        "artifact_images": len(artifact_paths),
        "docker_tags_verified": docker_verified if available_tags is not None else None,
        "sum_per_image_compressed_bytes_before_layer_deduplication": total_content_bytes,
        "errors": errors,
        "passed": not errors and len(artifact_paths) == len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all acquired full-study Docker images")
    parser.add_argument(
        "--feasibility",
        type=Path,
        default=Path("artifacts/study_image_feasibility.candidate.json"),
    )
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/images"))
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    parser.add_argument("--check-docker", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/study_image_acquisition.json")
    )
    args = parser.parse_args()

    feasibility = json.loads(args.feasibility.read_text(encoding="utf-8"))
    tags = docker_tags(args.distribution) if args.check_docker else None
    audit = validate(feasibility, args.artifact_root, tags)
    payload = {
        "schema_version": 1,
        "status": "PASS" if audit["passed"] else "FAIL",
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "feasibility_manifest_sha256": sha256(args.feasibility),
        "docker_inventory_checked": args.check_docker,
        **audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not audit["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
