from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def build_manifest(
    config: dict[str, Any],
    local_models: dict[str, Any],
    download: dict[str, Any],
) -> dict[str, Any]:
    configured = config["local_models"]
    models: dict[str, Any] = {}
    all_ready = True

    for model in configured.values():
        repo_id = str(model["model_id"])
        revision = str(model["revision"])
        if repo_id == download.get("repo_id"):
            verification = download.get("verification") or {}
            local_dir = Path(str(download.get("local_dir") or ""))
            revision_match = download.get("revision") == revision
            verified = bool(verification.get("passed"))
            cached = (
                download.get("status") == "COMPLETE"
                and revision_match
                and verified
                and local_dir.is_dir()
            )
            models[repo_id] = {
                "revision": revision,
                "cached": cached,
                "revision_match": revision_match,
                "gated": "manual",
                "exact_file_access": bool((download.get("access_check") or {}).get("passed")),
                "local_dir": str(local_dir.resolve()) if local_dir.is_dir() else str(local_dir),
                "verification": {
                    "passed": verified,
                    "expected_lfs_files": verification.get("expected_lfs_files"),
                    "verified_lfs_files": verification.get("verified_lfs_files"),
                    "verified_bytes": verification.get("verified_bytes"),
                    "missing": verification.get("missing", []),
                    "sha256_mismatches": verification.get("sha256_mismatches", []),
                },
            }
        else:
            observed = local_models.get(repo_id) or {}
            revisions = observed.get("revisions") or []
            revision_match = revision in revisions
            cached = bool(observed.get("hf_cache") or observed.get("explicit_path_exists"))
            models[repo_id] = {
                "revision": revision,
                "cached": cached,
                "revision_match": revision_match,
                "size_on_disk": observed.get("size_on_disk"),
            }
        all_ready = all_ready and bool(models[repo_id]["cached"]) and bool(
            models[repo_id]["revision_match"]
        )

    return {
        "schema_version": 2,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "status": "LOCAL_PILOT_MODELS_READY" if all_ready else "LOCAL_MODELS_INCOMPLETE",
        "models": models,
        "credential_checks": {
            "exact_gated_file_access": bool(
                (download.get("access_check") or {}).get("passed")
            ),
            "token_value_recorded": bool(download.get("token_value_recorded")),
        },
        "secret_values_recorded": bool(download.get("token_value_recorded")),
        "blocking_action": None
        if all_ready
        else "Complete and verify every exact local-model revision before execution.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the local-model access manifest from machine-readable evidence."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument(
        "--local-models", type=Path, default=Path("artifacts/local_models.json")
    )
    parser.add_argument(
        "--download-status",
        type=Path,
        default=Path("artifacts/model_download_status.json"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/model_access_manifest.json")
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = build_manifest(
        config,
        _load_json(args.local_models),
        _load_json(args.download_status),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
