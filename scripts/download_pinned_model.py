from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from tracecalib.instrumentation.redaction import redact_text


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, GatedRepoError):
        category = "gated_access_denied"
    elif isinstance(exc, HfHubHTTPError):
        category = "hub_http_error"
    elif isinstance(exc, (ConnectionError, TimeoutError)):
        category = "network_error"
    else:
        category = "unexpected_error"
    response = getattr(exc, "response", None)
    return {
        "category": category,
        "exception_type": type(exc).__name__,
        "http_status": getattr(response, "status_code", None),
        "message": redact_text(str(exc))[:2000],
    }


def load_model(config_path: Path, model_key: str) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        return dict(config["local_models"][model_key])
    except KeyError as exc:
        raise ValueError(f"Unknown local model key: {model_key}") from exc


def verify_lfs_files(repo_id: str, revision: str, local_dir: Path) -> dict[str, Any]:
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True, token=True)
    expected = {
        sibling.rfilename: sibling.lfs.sha256
        for sibling in info.siblings
        if sibling.lfs is not None and sibling.lfs.sha256
    }
    missing: list[str] = []
    mismatched: list[str] = []
    verified_bytes = 0
    for relative, expected_hash in sorted(expected.items()):
        path = local_dir / relative
        if not path.is_file():
            missing.append(relative)
            continue
        verified_bytes += path.stat().st_size
        if sha256(path) != expected_hash:
            mismatched.append(relative)
    return {
        "expected_lfs_files": len(expected),
        "verified_lfs_files": len(expected) - len(missing) - len(mismatched),
        "verified_bytes": verified_bytes,
        "missing": missing,
        "sha256_mismatches": mismatched,
        "passed": not missing and not mismatched,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Access-check, download, and verify an exact Hugging Face model revision."
    )
    parser.add_argument("--model-key", default="gemma_3_12b_it")
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument(
        "--status", type=Path, default=Path("artifacts/model_download_status.json")
    )
    parser.add_argument("--proxy", help="Optional HTTP/SOCKS proxy URL; never persisted.")
    parser.add_argument("--access-only", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help="Concurrent Hub downloads; keep low on unstable proxies.",
    )
    args = parser.parse_args()

    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")

    if args.proxy:
        os.environ["ALL_PROXY"] = args.proxy
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    model = load_model(args.config, args.model_key)
    repo_id = str(model["model_id"])
    revision = str(model["revision"])
    local_dir = args.local_dir or Path("models") / repo_id.replace("/", "__")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "model_key": args.model_key,
        "repo_id": repo_id,
        "revision": revision,
        "local_dir": str(local_dir.resolve()),
        "started_at_utc": now_utc(),
        "proxy_configured": bool(args.proxy or os.getenv("ALL_PROXY")),
        "token_value_recorded": False,
        "status": "CHECKING_ACCESS",
    }
    write_status(args.status, payload)

    try:
        hf_hub_download(repo_id, "config.json", revision=revision, token=True)
        payload["access_check"] = {"passed": True, "checked_at_utc": now_utc()}
        if args.access_only:
            payload["status"] = "ACCESS_CONFIRMED"
            return

        payload["status"] = "DOWNLOADING"
        write_status(args.status, payload)
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=local_dir,
            token=True,
            max_workers=args.max_workers,
        )
        payload["snapshot_path"] = str(Path(snapshot_path).resolve())
        payload["status"] = "DOWNLOADED_UNVERIFIED" if args.skip_verify else "VERIFYING"
        write_status(args.status, payload)

        if not args.skip_verify:
            verification = verify_lfs_files(repo_id, revision, local_dir)
            payload["verification"] = verification
            if not verification["passed"]:
                raise RuntimeError("Downloaded snapshot failed LFS SHA-256 verification")
        payload["status"] = "COMPLETE"
    except Exception as exc:
        payload["status"] = "BLOCKED" if isinstance(exc, GatedRepoError) else "FAILED"
        payload["error"] = error_payload(exc)
        raise
    finally:
        payload["finished_at_utc"] = now_utc()
        write_status(args.status, payload)


if __name__ == "__main__":
    main()
