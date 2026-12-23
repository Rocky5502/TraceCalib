"""Process-local requests adapter for deterministic SWE-bench raw-file access."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import posixpath
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit


def _canonical_raw_url(url: str) -> str:
    """Normalize dot segments without changing host, query, or fragment."""
    parsed = urlsplit(url)
    normalized_path = posixpath.normpath(parsed.path)
    if parsed.path.endswith("/") and not normalized_path.endswith("/"):
        normalized_path += "/"
    return urlunsplit(parsed._replace(path=normalized_path))


def _install() -> None:
    cache_name = os.environ.get("TRACECALIB_SWEBENCH_RAW_CACHE")
    if not cache_name:
        return

    import requests

    cache = json.loads(Path(cache_name).read_text(encoding="utf-8"))
    if cache.get("network_mode") != "offline_local_image_git_objects":
        raise RuntimeError("Refusing an unrecognized SWE-bench offline cache")
    entries: dict[str, dict[str, Any]] = cache["urls"]
    original = requests.sessions.Session.request

    def cached_request(
        session: requests.Session, method: str, url: str, *args: Any, **kwargs: Any
    ) -> requests.Response:
        if not url.startswith("https://raw.githubusercontent.com/"):
            return original(session, method, url, *args, **kwargs)
        if method.upper() != "GET":
            raise RuntimeError(f"Offline SWE-bench cache only supports GET: {method} {url}")
        cache_url = _canonical_raw_url(url)
        if cache_url not in entries:
            raise RuntimeError(f"Offline SWE-bench raw-file cache miss: {url}")
        entry = entries[cache_url]
        body = base64.b64decode(entry["body_base64"], validate=True)
        if hashlib.sha256(body).hexdigest() != entry["body_sha256"]:
            raise RuntimeError(f"Offline SWE-bench cache integrity failure: {url}")
        response = requests.Response()
        response.status_code = int(entry["status_code"])
        response.url = url
        response._content = body
        response.encoding = "utf-8"
        response.request = requests.Request(method=method.upper(), url=url).prepare()
        return response

    requests.sessions.Session.request = cached_request


_install()
