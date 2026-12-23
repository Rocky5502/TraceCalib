from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and compact a SWE-bench gold report without copying the gold patch"
    )
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts/gold_validation.json"))
    parser.add_argument("--instance-id", default="astropy__astropy-13236")
    parser.add_argument(
        "--gold-patch-sha256",
        default="e3366b1923660fb0ae2bbc8fb16981184e77fc3f9e3669727f1a3e6061ddaa6d",
    )
    parser.add_argument(
        "--harness-revision", default="2f621d545de944b174bf81894d9d11936b5bb8ae"
    )
    parser.add_argument(
        "--image-manifest-digest",
        default="sha256:98ecd819c7c599075f8b267aea8b9a4a2df9a558e73e4fb42fd60eb742fe3a7c",
    )
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    resolved = args.instance_id in report.get("resolved_ids", [])
    exact_scope = (
        report.get("total_instances") == 1
        and report.get("submitted_instances") == 1
        and report.get("completed_instances") == 1
        and report.get("error_instances") == 0
        and report.get("submitted_ids") == [args.instance_id]
    )
    status = "PASS" if resolved and exact_scope else "FAIL"
    compact = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "status": status,
        "instance_id": args.instance_id,
        "resolved": resolved,
        "error_instances": report.get("error_instances"),
        "dataset_id": "princeton-nlp/SWE-bench_Verified",
        "dataset_revision": "c104f84",
        "dataset_parquet_sha256": (
            "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd"
        ),
        "gold_patch_sha256": args.gold_patch_sha256,
        "harness_revision": args.harness_revision,
        "harness_version": "3.0.8",
        "image_source": (
            "ghcr.io/epoch-research/"
            "swe-bench.eval.x86_64.astropy__astropy-13236:latest"
        ),
        "image_manifest_digest": args.image_manifest_digest,
        "raw_report_sha256": sha256(args.report),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(compact, indent=2))
    if status != "PASS":
        raise SystemExit("Gold validation did not pass exact-scope checks")


if __name__ == "__main__":
    main()
