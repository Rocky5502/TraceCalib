from __future__ import annotations

import argparse

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict sentinel check for the local chat API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    response = httpx.post(
        f"{args.base_url}/chat/completions",
        json={
            "model": args.model,
            "messages": [{"role": "user", "content": "Reply with exactly TRACE_API_OK"}],
            "max_tokens": 16,
            "temperature": 0,
        },
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    content = payload["choices"][0]["message"]["content"].strip()
    print(f"status_code={response.status_code}")
    print(f"content={content}")
    print(f"usage={payload['usage']}")
    if content != "TRACE_API_OK":
        raise SystemExit("Local API sentinel mismatch")


if __name__ == "__main__":
    main()
