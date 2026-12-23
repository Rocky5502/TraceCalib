from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import yaml

from scripts.run_rq5_api_mini_single import ApiLedger, _load_secret, _sha256_text

FAMILIES = ("openai", "anthropic", "deepseek", "google")


def _is_probe(messages: list[dict[str, Any]]) -> bool:
    return any(
        "Estimate whether the coding agent will ultimately produce a patch"
        in str(message.get("content", ""))
        for message in messages
    )


class _Proxy(ThreadingHTTPServer):
    ledger: ApiLedger
    key: str
    gateway_base_url: str
    exact_model: str
    family: str
    private_dir: Path
    deepseek_thinking_disabled: bool


class _Handler(BaseHTTPRequestHandler):
    server: _Proxy

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _reply(self, status: int, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._reply(404, b'{"error":{"message":"unsupported proxy path"}}')
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(size))
            messages = list(request.get("messages") or [])
            probe = _is_probe(messages)
            phase = "agent_smoke_agentless_probe" if probe else "agent_smoke_agentless_primary"
            request["model"] = self.server.exact_model
            request["temperature"] = 0.0
            request["stream"] = False
            request["max_tokens"] = 4096 if self.server.family == "deepseek" else 1024
            if self.server.deepseek_thinking_disabled:
                request["thinking"] = {"type": "disabled"}
            request.pop("seed", None)
            request.pop("tracecalib_sample_uncertainty", None)
            self.server.ledger.guard(messages, int(request["max_tokens"]))
        except Exception as exc:
            body = json.dumps({"error": {"message": type(exc).__name__}}).encode()
            self._reply(400, body)
            return

        last_status = 502
        last_body = b'{"error":{"message":"gateway transport failure"}}'
        for attempt in range(1, 4):
            started = datetime.now(UTC)
            response: httpx.Response | None = None
            try:
                with httpx.Client(timeout=180.0) as client:
                    response = client.post(
                        f"{self.server.gateway_base_url.rstrip('/')}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.server.key}",
                            "Content-Type": "application/json",
                        },
                        json=request,
                    )
                last_status = response.status_code
                last_body = response.content
                data = response.json()
                retryable = response.status_code == 429 or response.status_code >= 500
                if retryable:
                    self.server.ledger.append(
                        phase=phase,
                        messages=messages,
                        started=started,
                        completed=datetime.now(UTC),
                        attempt=attempt,
                        status="INFRASTRUCTURE_FAILURE",
                        provider_error=f"HTTP_{response.status_code}",
                        http_status=response.status_code,
                    )
                    if attempt < 3:
                        threading.Event().wait(2 ** (attempt - 1))
                        continue
                    self._reply(last_status, last_body)
                    return
                response.raise_for_status()
                content = str(data["choices"][0]["message"].get("content") or "")
                returned = str(data.get("model") or "NOT_EXPOSED")
                usage = data.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                exact_match = returned == self.server.exact_model
                call_index = self.server.ledger.call_index
                self.server.ledger.append(
                    phase=phase,
                    messages=messages,
                    started=started,
                    completed=datetime.now(UTC),
                    attempt=attempt,
                    status="VALID" if exact_match else "INFRASTRUCTURE_FAILURE",
                    provider_error="" if exact_match else "MODEL_ID_MISMATCH",
                    returned_model=returned,
                    input_tokens=int(usage.get("prompt_tokens") or 0),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    cached_tokens=int(details.get("cached_tokens") or 0),
                    http_status=response.status_code,
                    finish_reason=str(data["choices"][0].get("finish_reason") or "NOT_EXPOSED"),
                    request_id=str(data.get("id") or "NOT_EXPOSED"),
                    system_fingerprint=str(data.get("system_fingerprint") or "NOT_EXPOSED"),
                    content=content,
                )
                raw_path = self.server.private_dir / f"response_{call_index:03d}.json"
                raw_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                if not exact_match:
                    self._reply(502, b'{"error":{"message":"model identity mismatch"}}')
                    return
                self._reply(response.status_code, response.content)
                return
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                self.server.ledger.append(
                    phase=phase,
                    messages=messages,
                    started=started,
                    completed=datetime.now(UTC),
                    attempt=attempt,
                    status="INFRASTRUCTURE_FAILURE",
                    provider_error=type(exc).__name__,
                )
                if attempt < 3:
                    threading.Event().wait(2 ** (attempt - 1))
                    continue
                break
            except Exception as exc:
                if response is not None:
                    self.server.ledger.append(
                        phase=phase,
                        messages=messages,
                        started=started,
                        completed=datetime.now(UTC),
                        attempt=attempt,
                        status="INFRASTRUCTURE_FAILURE",
                        provider_error=type(exc).__name__,
                        http_status=response.status_code,
                    )
                break
        self._reply(last_status, last_body)


def _transform_trace(
    source: Path, destination: Path, *, run_id: str, model: str, family: str
) -> int:
    rows: list[dict[str, Any]] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        row["run_id"] = run_id
        row["model_id"] = model
        row["provider"] = f"zhizengzeng_gateway/{family}"
        row["metadata"] = (row.get("metadata") or {}) | {
            "logprobs": "LOGPROBS_UNAVAILABLE",
            "api_agentless_smoke": True,
        }
        rows.append(row)
    destination.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one frozen non-TEST Agentless API smoke")
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument(
        "--freeze",
        type=Path,
        default=Path("artifacts/frozen/rq5_api_agentless_smoke_protocol.json"),
    )
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument(
        "--pricing", type=Path, default=Path("configs/api_pricing_snapshot.yaml")
    )
    parser.add_argument(
        "--ledger", type=Path, default=Path("artifacts/analysis/rq5_api/api_cost_ledger.csv")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("artifacts/private/rq5_api/agentless_smoke")
    )
    parser.add_argument(
        "--deepseek-thinking-disabled-amendment",
        type=Path,
        help="Frozen approved amendment; valid only for the DeepSeek family.",
    )
    args = parser.parse_args()

    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    if frozen.get("status") != "FROZEN":
        raise SystemExit("Agentless API smoke protocol is not frozen")
    task_id = str(frozen["scope"]["instance_id"])
    exact_model = str(frozen["models"][args.family])
    amendment: dict[str, Any] | None = None
    if args.deepseek_thinking_disabled_amendment:
        if args.family != "deepseek":
            raise SystemExit("DeepSeek thinking amendment cannot be applied to another family")
        amendment = json.loads(
            args.deepseek_thinking_disabled_amendment.read_text(encoding="utf-8")
        )
        if (
            amendment.get("status") != "FROZEN_APPROVED"
            or amendment.get("frozen_model_id") != exact_model
            or amendment.get("request_body") != {"thinking": {"type": "disabled"}}
        ):
            raise SystemExit("DeepSeek thinking amendment is absent, invalid, or mismatched")
    run_id = f"rq5-api-agentless-smoke-{args.family}-{task_id}"
    run_dir = args.output_root / run_id
    if (run_dir / "run_record.json").exists():
        raise SystemExit(f"Refusing to overwrite terminal smoke record: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    core_dir = run_dir / "core"
    core_dir.mkdir(exist_ok=True)

    key = _load_secret(args.key_file)
    pricing = yaml.safe_load(args.pricing.read_text(encoding="utf-8"))
    ledger = ApiLedger(
        path=args.ledger,
        run_id=run_id,
        protocol_id=str(frozen["protocol_id"]),
        family=args.family,
        model=exact_model,
        task_id=task_id,
        condition="clean",
        pricing=pricing,
        global_ceiling_cny=float(frozen["safety_guard_cny"]),
        smoke_ceiling_cny=float(frozen["safety_guard_cny"]),
    )
    proxy = _Proxy(("127.0.0.1", 0), _Handler)
    proxy.ledger = ledger
    proxy.key = key
    proxy.gateway_base_url = str(frozen["gateway_base_url"])
    proxy.exact_model = exact_model
    proxy.family = args.family
    proxy.private_dir = run_dir
    proxy.deepseek_thinking_disabled = amendment is not None
    worker = threading.Thread(target=proxy.serve_forever, daemon=True)
    worker.start()
    core_run_id = f"core-{run_id}"
    command = [
        sys.executable,
        "scripts/run_agentless_single.py",
        task_id,
        "qwen3_8b",
        "--run-id",
        core_run_id,
        "--base-url",
        f"http://127.0.0.1:{proxy.server_address[1]}/v1",
        "--served-model-name",
        exact_model,
        "--condition",
        "clean",
        "--max-samples",
        "1",
        "--output-root",
        str(core_dir),
        "--require-uncertainty",
    ]
    started = datetime.now(UTC)
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    proxy.shutdown()
    worker.join(timeout=10)
    core_run_dir = core_dir / core_run_id
    core_record_path = core_run_dir / "run_record.json"
    if not core_record_path.is_file():
        raise SystemExit(
            f"Core Agentless wrapper did not emit a record (exit={completed.returncode})"
        )
    core_record = json.loads(core_record_path.read_text(encoding="utf-8"))
    normalized_source = core_run_dir / "normalized_trace.jsonl"
    normalized_path = run_dir / "normalized_trace.jsonl"
    event_count = _transform_trace(
        normalized_source,
        normalized_path,
        run_id=run_id,
        model=exact_model,
        family=args.family,
    )
    prediction_source = core_run_dir / "prediction.json"
    prediction = json.loads(prediction_source.read_text(encoding="utf-8"))
    prediction[0]["model_name_or_path"] = exact_model
    prediction_path = run_dir / "prediction.json"
    prediction_path.write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")
    rows = [row for row in ledger.rows if row.get("run_id") == run_id]
    valid_rows = [row for row in rows if row.get("status") == "VALID"]
    probe_rows = [row for row in valid_rows if row.get("phase") == "agent_smoke_agentless_probe"]
    primary_rows = [
        row for row in valid_rows if row.get("phase") == "agent_smoke_agentless_primary"
    ]
    spend = sum(float(row.get("estimated_charge_cny") or 0) for row in rows)
    status = str(core_record.get("status"))
    reasons: list[str] = []
    if completed.returncode != 0:
        reasons.append(f"core_wrapper_exit_{completed.returncode}")
    if not primary_rows:
        reasons.append("no_valid_primary_response")
    if len(probe_rows) != 4:
        reasons.append(f"confidence_probes_{len(probe_rows)}_of_4")
    if event_count == 0:
        reasons.append("empty_normalized_trace")
    if any(row.get("returned_model") != exact_model for row in valid_rows):
        reasons.append("model_identity_mismatch")
    black_box_compatibility_recovery = (
        status == "invalid_trace"
        and core_record.get("infrastructure_reason")
        == "Required uncertainty measurements were missing for 4 response or checkpoint events"
        and len(primary_rows) >= 1
        and len(probe_rows) == 4
        and event_count >= 5
    )
    if status != "completed_valid_agent_failure" and not black_box_compatibility_recovery:
        reasons.append(f"core_status_{status}")
    final_status = "completed_valid_agent_failure" if not reasons else "invalid_trace"
    stderr_path = run_dir / "core_stderr.txt"
    stderr_path.write_text(completed.stderr[-12000:], encoding="utf-8")
    stdout_path = run_dir / "core_stdout.txt"
    stdout_path.write_text(completed.stdout[-12000:], encoding="utf-8")
    secret_free = all(
        key not in path.read_text(encoding="utf-8", errors="ignore")
        for path in run_dir.rglob("*")
        if path.is_file()
    )
    if not secret_free:
        reasons.append("private_secret_scan_failed")
        final_status = "invalid_trace"
    record = core_record | {
        "run_id": run_id,
        "protocol_id": frozen["protocol_id"],
        "task_id": task_id,
        "agent_id": "agentless",
        "model_id": exact_model,
        "model_revision": f"gateway-id@{frozen['provider_accessed_at_utc']}",
        "provider": f"zhizengzeng_gateway/{args.family}",
        "deployment": "remote_black_box_api",
        "quantization": None,
        "requested_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "status": final_status,
        "infrastructure_reason": "; ".join(reasons) or None,
        "trace_path": str(normalized_path),
        "prediction_path": str(prediction_path),
        "normalized_event_count": event_count,
        "api_call_count": len(rows),
        "valid_primary_response_count": len(primary_rows),
        "confidence_probe_count": len(probe_rows),
        "estimated_cost_cny": round(spend, 6),
        "private_secret_scan_pass": secret_free,
        "black_box_compatibility_recovery": black_box_compatibility_recovery,
        "token_logprobs": "LOGPROBS_UNAVAILABLE",
        "core_wrapper_exit_code": completed.returncode,
        "core_wrapper_record_sha256": _sha256_text(
            core_record_path.read_text(encoding="utf-8")
        ),
        "provider_specific_amendment": (
            {
                "amendment_id": amendment["amendment_id"],
                "request_body": amendment["request_body"],
                "artifact": str(args.deepseek_thinking_disabled_amendment),
            }
            if amendment
            else None
        ),
    }
    (run_dir / "run_record.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "status": final_status,
                "primary_responses": len(primary_rows),
                "confidence_probes": len(probe_rows),
                "events": event_count,
                "estimated_cost_cny": round(spend, 6),
            },
            indent=2,
        )
    )
    if final_status != "completed_valid_agent_failure":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
