"""Screen an outcome-blind, repository-stratified prefix for immutable image digests."""

from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from scripts.audit_rq3_pro_v2_exposure import COLUMNS, SCOPE
from scripts.run_rq3_action_admission_gate import digest, now
from scripts.run_rq3_pro_v2_live_pair import write_json

REPOSITORY = "scaleapi/swe-bench_pro-v2"
SEED = 20261203
PER_REPOSITORY = 12
EXPOSURE = Path("artifacts/audits/rq3_pro_v2_local_exposure_20261203.json")


def image_manifest(client: httpx.Client, row: dict, token: str) -> dict:
    instance = row["instance_id"]
    if row["docker_image"] != f"ghcr.io/{REPOSITORY}:{instance}":
        raise ValueError("Image name differs from the pinned dataset")
    try:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": ", ".join((
                "application/vnd.oci.image.manifest.v1+json",
                "application/vnd.oci.image.index.v1+json",
                "application/vnd.docker.distribution.manifest.v2+json",
                "application/vnd.docker.distribution.manifest.list.v2+json",
            )),
        }
        registry = f"https://ghcr.io/v2/{REPOSITORY}/manifests"
        response = client.get(
            f"{registry}/{instance}", headers=headers,
        )
        if response.status_code != 200:
            return row | {"status": f"HTTP_{response.status_code}"}
        actual = "sha256:" + digest(response.content)
        payload = response.json()
        if response.headers.get("docker-content-digest") != actual:
            return row | {"status": "INVALID_REGISTRY_RECEIPT"}
        index_digest = None
        if "manifests" in payload:
            [linux] = [
                descriptor for descriptor in payload["manifests"]
                if descriptor.get("platform", {}).get("os") == "linux"
                and descriptor.get("platform", {}).get("architecture") == "amd64"
            ]
            index_digest = actual
            actual = linux["digest"]
            manifest = client.get(f"{registry}/{actual}", headers=headers)
            if manifest.status_code != 200 or "sha256:" + digest(manifest.content) != actual:
                return row | {"status": "INVALID_PLATFORM_MANIFEST"}
            payload = manifest.json()
        if not payload.get("layers"):
            return row | {"status": "INVALID_REGISTRY_RECEIPT"}
        return row | {
            "status": "DIGEST_VERIFIED",
            "image_digest": actual,
            "image_index_digest": index_digest,
            "compressed_layer_bytes": sum(layer["size"] for layer in payload["layers"]),
        }
    except (httpx.HTTPError, ValueError, KeyError) as error:
        return row | {"status": type(error).__name__}


def screen(prior: Path | None) -> dict:
    scope = json.loads(SCOPE.read_bytes())
    exposure = json.loads(EXPOSURE.read_bytes())
    if exposure["status"] != "NO_LOCAL_MATCHES_FOUND":
        raise ValueError("Resolve local exposure matches before ordering candidates")
    previously_verified = {}
    if prior is not None:
        history = json.loads(prior.read_bytes())
        if history["selection_seed"] != SEED or history["exposure_audit_sha256"] != digest(
            EXPOSURE.read_bytes()
        ):
            raise ValueError("Existing registry screen belongs to another candidate pool")
        previously_verified = {
            row["instance_id"]: row for row in history["rows"] if row["status"] == "DIGEST_VERIFIED"
        }

    def check(client: httpx.Client, row: dict, token: str) -> dict:
        cached = previously_verified.get(row["instance_id"])
        if cached is not None:
            if any(cached[k] != row[k] for k in COLUMNS):
                raise ValueError("Previously screened row differs from the pinned metadata")
            return cached
        return image_manifest(client, row, token)
    revision = scope["dataset_revision"]
    url = (
        f"https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/resolve/{revision}"
        "/data/default/test-00000-of-00001.parquet"
    )
    with httpx.Client(timeout=22, follow_redirects=True) as client:
        source = client.get(url)
        source.raise_for_status()
        if digest(source.content) != exposure["dataset_parquet_sha256"]:
            raise ValueError("Pinned V2 Parquet differs from the exposure audit")
        rows = pq.read_table(io.BytesIO(source.content), columns=COLUMNS).to_pylist()
        fixture = scope["feasibility_fixture"]["instance_id"]
        rows = [
            row for row in rows
            if row["repo_language"] == "python" and row["instance_id"] != fixture
        ]
        strata = sorted({row["repo"] for row in rows})
        ranked = [
            row
            for repo in strata
            for row in sorted(
                (r for r in rows if r["repo"] == repo),
                key=lambda r: digest(f"{SEED}:{r['instance_id']}".encode()),
            )[:PER_REPOSITORY]
        ]
        response = client.get(
            "https://ghcr.io/token",
            params={"service": "ghcr.io", "scope": f"repository:{REPOSITORY}:pull"},
        )
        response.raise_for_status()
        token = response.json()["token"]
        with ThreadPoolExecutor(max_workers=6) as pool:
            checked = list(pool.map(lambda row: check(client, row, token), ranked))
    return {
        "status": "CANDIDATE_IMAGE_SCREEN",
        "at_utc": now(), "selection_seed": SEED, "rank_rule": "SHA256(seed + ':' + task ID)",
        "candidate_prefix_per_repository": PER_REPOSITORY,
        "exposure_audit_sha256": digest(EXPOSURE.read_bytes()),
        "study_cohort_frozen": False, "outcomes_read": False, "images_pulled": 0,
        "prior_screen_sha256": digest(prior.read_bytes()) if prior is not None else None,
        "rows": checked,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--prior-audit", type=Path)
    args = cli.parse_args()
    result = screen(args.prior_audit)
    write_json(args.out, result)
    print(f"{sum(row['status'] == 'DIGEST_VERIFIED' for row in result['rows'])} verified")
