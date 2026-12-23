from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def test_sitecustomize_serves_verified_cache_without_network(tmp_path: Path) -> None:
    body = b"pytest==8.3\n"
    url = "https://raw.githubusercontent.com/org/repo/commit/requirements.txt"
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps(
            {
                "network_mode": "offline_local_image_git_objects",
                "urls": {
                    url: {
                        "status_code": 200,
                        "body_base64": base64.b64encode(body).decode("ascii"),
                        "body_sha256": hashlib.sha256(body).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    adapter = Path("compat/swebench_offline").resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(adapter)
    env["TRACECALIB_SWEBENCH_RAW_CACHE"] = str(cache)
    completed = subprocess.run(
        [sys.executable, "-c", f"import requests; print(requests.get({url!r}).text, end='')"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == body.decode()


def test_sitecustomize_normalizes_raw_github_dot_segments(tmp_path: Path) -> None:
    body = b"sphinx>=4\n"
    cached_url = "https://raw.githubusercontent.com/org/repo/commit/requirements/doc/base.txt"
    requested_url = (
        "https://raw.githubusercontent.com/org/repo/commit/requirements/dev/../doc/base.txt"
    )
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps(
            {
                "network_mode": "offline_local_image_git_objects",
                "urls": {
                    cached_url: {
                        "status_code": 200,
                        "body_base64": base64.b64encode(body).decode("ascii"),
                        "body_sha256": hashlib.sha256(body).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    adapter = Path("compat/swebench_offline").resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(adapter)
    env["TRACECALIB_SWEBENCH_RAW_CACHE"] = str(cache)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import requests; print(requests.get({requested_url!r}).text, end='')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == body.decode()
