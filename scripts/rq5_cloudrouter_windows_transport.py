"""Keep the RQ5 agent in WSL while sending exact CloudRouter HTTP via Windows."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import httpx

ORIGIN = "https://console.cloudrouter.online"
PATHS = {"/v1/chat/completions", "/v1/messages"}


def _worker() -> None:
    request = json.load(sys.stdin)
    url = httpx.URL(request["url"])
    if (
        url.scheme != "https" or url.host != "console.cloudrouter.online" or url.port is not None
        or url.path not in PATHS or url.query or url.userinfo or url.fragment
    ):
        raise ValueError("CloudRouter relay accepts only its registered HTTPS routes")
    with httpx.Client(
        timeout=request["timeout"], trust_env=False, follow_redirects=False,
    ) as client:
        try:
            response = client.post(
                url, headers=request["headers"], content=base64.b64decode(request["content"]),
            )
        except httpx.HTTPError as exc:
            result = {"transport_error": type(exc).__name__}
        else:
            result = {"http_status": response.status_code,
                      "content": base64.b64encode(response.content).decode("ascii")}
    json.dump(result, sys.stdout)


class WindowsTransport(httpx.BaseTransport):
    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        checkout = Path(__file__).resolve().parents[1]
        self.python = checkout / ".venv/Scripts/python.exe"
        if not self.python.is_file():
            raise ValueError("The existing Windows API environment is unavailable")
        self.worker = subprocess.check_output(
            ["wslpath", "-w", str(Path(__file__).resolve())], text=True, timeout=10,
        ).strip()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method != "POST" or path not in PATHS or str(request.url) != ORIGIN + path:
            raise ValueError("Unexpected method or origin in CloudRouter relay")
        headers = {key: request.headers[key] for key in ("Authorization", "Content-Type")}
        if "anthropic-version" in request.headers:
            headers["anthropic-version"] = request.headers["anthropic-version"]
        payload = {
            "url": str(request.url), "timeout": self.timeout, "headers": headers,
            "content": base64.b64encode(request.read()).decode("ascii"),
        }
        try:
            output = subprocess.run(
                [str(self.python), self.worker], input=json.dumps(payload), encoding="utf-8",
                capture_output=True, timeout=self.timeout + 20, check=True,
            )
            reply = json.loads(output.stdout)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            raise httpx.TransportError("CloudRouter Windows relay failed") from exc
        if "transport_error" in reply:
            if reply["transport_error"] == "ConnectTimeout":
                raise httpx.ConnectTimeout("CloudRouter Windows TLS connection timed out")
            raise httpx.TransportError("CloudRouter Windows HTTPS transport failed")
        return httpx.Response(reply["http_status"], content=base64.b64decode(reply["content"]))


if __name__ == "__main__":
    _worker()
