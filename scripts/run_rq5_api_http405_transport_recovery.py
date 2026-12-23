"""Run the single authorized synthetic transport probe for the RQ5 HTTP-405 stop."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

AUTHORIZATION = (
    "AUTHORIZE RQ5 API HTTP405 TRANSPORT RECOVERY: permit one synthetic non-study probe capped "
    "at 8 completion tokens and CNY 0.10 and, only on exact frozen-model PASS, one infrastructure "
    "retry of the failed cell; otherwise stop."
)


def _load_secret(path: Path) -> str:
    values = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    values = [value for value in values if value and not value.startswith("#")]
    if len(values) != 1 or "=" in values[0]:
        raise ValueError("gateway key file must contain one unlabeled value")
    return values[0]


def probe(
    *,
    base_url: str,
    key: str,
    expected_model: str,
    client: httpx.Client,
    authorized_at_utc: str,
) -> dict[str, Any]:
    payload = {
        "model": expected_model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8,
        "stream": False,
    }
    response = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
    )
    body: dict[str, Any] = {}
    try:
        parsed = response.json()
        if isinstance(parsed, dict):
            body = parsed
    except ValueError:
        pass
    returned_model = body.get("model")
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    choices = body.get("choices") if isinstance(body.get("choices"), list) else []
    exact_identity = response.status_code == 200 and returned_model == expected_model
    return {
        "schema_version": "rq5-api-http405-transport-recovery-v1",
        "status": "PASS" if exact_identity else "FAIL_STOP",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "authorized_at_utc": authorized_at_utc,
        "authorization": AUTHORIZATION,
        "base_url": base_url.rstrip("/"),
        "expected_model": expected_model,
        "http_status": response.status_code,
        "returned_model": returned_model,
        "exact_frozen_model_identity": exact_identity,
        "response_sha256": hashlib.sha256(response.content).hexdigest(),
        "response_content_recorded": False,
        "visible_content_present": bool(
            choices
            and isinstance(choices[0], dict)
            and isinstance(choices[0].get("message"), dict)
            and choices[0]["message"].get("content")
        ),
        "finish_reason": choices[0].get("finish_reason") if choices else None,
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "executed_synthetic_calls": 1,
        "study_data_in_prompt": False,
        "completion_token_cap": 8,
        "cost_ceiling_cny": 0.1,
        "credential_value_recorded": False,
        "study_retry_allowed": exact_identity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument("--base-url", default="https://api.zhizengzeng.com/v1")
    parser.add_argument("--authorized-at-utc", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if candidate.get("status") != "PROPOSED_NOT_AUTHORIZED":
        raise ValueError("unexpected transport-recovery candidate status")
    if candidate.get("maximum_additional_synthetic_calls") != 1:
        raise ValueError("transport-recovery candidate does not permit exactly one call")
    if candidate.get("synthetic_probe_cost_ceiling_cny") != 0.1:
        raise ValueError("transport-recovery cost ceiling changed")
    expected_model = str(protocol["models"]["anthropic"])
    key = _load_secret(args.key_file)
    try:
        with httpx.Client(timeout=180.0) as client:
            result = probe(
                base_url=args.base_url,
                key=key,
                expected_model=expected_model,
                client=client,
                authorized_at_utc=args.authorized_at_utc,
            )
    finally:
        key = ""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "http_status": result["http_status"],
                "exact_frozen_model_identity": result["exact_frozen_model_identity"],
                "study_retry_allowed": result["study_retry_allowed"],
            }
        )
    )


if __name__ == "__main__":
    main()
