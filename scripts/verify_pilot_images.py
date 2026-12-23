from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _docker(distribution: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["wsl.exe", "-d", distribution, "--", "docker", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify all pinned pilot images at runtime")
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/pilot_task_manifest.json"))
    parser.add_argument("--images", type=Path, default=Path("artifacts/images"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/image_inventory.json"))
    args = parser.parse_args()

    task_ids = [str(row["instance_id"]) for row in _load(args.tasks)["tasks"]]
    rows: list[dict[str, Any]] = []
    for index, instance_id in enumerate(task_ids, start=1):
        artifact_path = args.images / f"{instance_id}.json"
        artifact = _load(artifact_path)
        source_image = str(artifact["source_image"])
        harness_image = str(artifact["local_harness_image"])
        expected_digest = str(artifact["manifest_digest"])
        source = _docker(
            args.distribution,
            "image",
            "inspect",
            "--format",
            "{{json .RepoDigests}}|{{.Id}}",
            source_image,
        )
        harness = _docker(
            args.distribution,
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            harness_image,
        )
        testbed = _docker(
            args.distribution,
            "run",
            "--rm",
            "--network",
            "none",
            harness_image,
            "/bin/bash",
            "-lc",
            "test -d /testbed && test -d /testbed/.git",
        )
        source_text = source.stdout.strip()
        source_digest_match = expected_digest in source_text
        source_id = source_text.rsplit("|", maxsplit=1)[-1] if "|" in source_text else ""
        harness_id = harness.stdout.strip()
        passed = (
            source.returncode == 0
            and harness.returncode == 0
            and testbed.returncode == 0
            and source_digest_match
            and source_id == harness_id
        )
        rows.append(
            {
                "instance_id": instance_id,
                "source_image": source_image,
                "harness_image": harness_image,
                "manifest_digest": expected_digest,
                "source_digest_match": source_digest_match,
                "source_image_id": source_id,
                "harness_image_id": harness_id,
                "same_image_id": source_id == harness_id and bool(source_id),
                "testbed_git_present": testbed.returncode == 0,
                "passed": passed,
            }
        )
        print(f"[{index}/{len(task_ids)}] {instance_id}: {'PASS' if passed else 'FAIL'}")

    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "distribution": args.distribution,
        "task_count": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.out)
    if payload["passed"] != len(rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
