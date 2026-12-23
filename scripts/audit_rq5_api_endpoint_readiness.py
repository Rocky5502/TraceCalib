"""Check the frozen gateway or a proposed CloudRouter catalog without inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

EXPECTED_MODELS = (
    "gpt-5.6-terra",
    "claude-sonnet-5",
    "deepseek-flash",
    "gemini-3.7-flash",
)
CLOUDROUTER_GROUP_KEY_FIELDS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "google": "GEMINI_API_KEY",
}
FROZEN_PROTOCOL = (
    Path(__file__).resolve().parents[1]
    / "artifacts/frozen/rq5_api_main_protocol.deepseek-canonical-endpoint.smoke-passed.v1.json"
)


def _load_secret(path: Path) -> str:
    values = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    values = [value for value in values if value and not value.startswith("#")]
    if len(values) != 1 or "=" in values[0]:
        raise ValueError("gateway key file must contain one unlabeled value")
    return values[0]


def audit(base_url: str, key: str, client: httpx.Client) -> dict[str, Any]:
    models_response = client.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {key}"},
    )
    models_response.raise_for_status()
    payload = models_response.json()
    model_ids = {str(row.get("id")) for row in payload.get("data", [])}
    options_response = client.options(f"{base_url.rstrip('/')}/chat/completions")
    empty_post_response = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Content-Type": "application/json"},
        json={},
    )
    return {
        "schema_version": "rq5-api-endpoint-readiness-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "base_url": base_url.rstrip("/"),
        "models_status": models_response.status_code,
        "model_count": len(model_ids),
        "expected_models_present": {model: model in model_ids for model in EXPECTED_MODELS},
        "models_response_sha256": hashlib.sha256(models_response.content).hexdigest(),
        "chat_options_status": options_response.status_code,
        "chat_unauthenticated_empty_post_status": empty_post_response.status_code,
        "inference_requests": 0,
        "billable_calls": 0,
        "credential_value_recorded": False,
        "ready_for_study_retry": False,
        "reason": "nonretryable authenticated study POST HTTP 405 remains unresolved",
    }


def cloudrouter_catalog_url(base_url: str) -> str:
    """Use the console-provided API base with exactly one v1 prefix."""
    parts = urlsplit(base_url)
    host = parts.hostname or ""
    documentation_hosts = {"doc.cloudrouter.online", "docs.cloudrouter.online"}
    if (
        parts.scheme != "https"
        or not (host == "cloudrouter.online" or host.endswith(".cloudrouter.online"))
        or host in documentation_hosts
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.query
        or parts.fragment
        or parts.path.rstrip("/") not in ("", "/v1")
    ):
        raise ValueError("Set CLOUDROUTER_BASE_URL to the HTTPS API base from the API Key page.")
    return f"https://{host}/v1/models"


def audit_cloudrouter_catalog(
    base_url: str,
    key: str,
    client: httpx.Client,
    *,
    expected_models: tuple[str, ...] = EXPECTED_MODELS,
) -> dict[str, Any]:
    url = cloudrouter_catalog_url(base_url)
    if not key:
        raise ValueError("CLOUDROUTER_API_KEY is missing.")
    response = client.get(url, headers={"Authorization": f"Bearer {key}"}, follow_redirects=False)
    model_ids = set()
    if response.status_code == 200:
        try:
            rows = response.json()["data"]
            if not isinstance(rows, list):
                raise ValueError
            model_ids = {row["id"] for row in rows if isinstance(row["id"], str)}
        except (ValueError, KeyError, TypeError):
            raise ValueError("CloudRouter returned an invalid model catalog.") from None
    return {
        "schema_version": "rq5-cloudrouter-catalog-check-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "method": "GET",
        "catalog_url": url,
        "models_status": response.status_code,
        "model_count": len(model_ids),
        "expected_models_present": {model: model in model_ids for model in expected_models},
        "models_response_sha256": hashlib.sha256(response.content).hexdigest(),
        "inference_requests": 0,
        "billable_calls": 0,
        "ready_for_study_retry": False,
    }


def audit_cloudrouter_groups(
    base_url: str, env: dict[str, str], client: httpx.Client, models: dict[str, str],
) -> dict[str, Any]:
    """Check API keys already known to belong to separate CloudRouter groups."""
    url = cloudrouter_catalog_url(base_url)
    groups = {}
    for family, field in CLOUDROUTER_GROUP_KEY_FIELDS.items():
        if family not in models:
            raise ValueError(f"Frozen protocol is missing the {family} family.")
        key = env.get(field, "").strip("'\"")
        group = {"expected_model": models[family], "key_field": field}
        if key:
            try:
                group.update(audit_cloudrouter_catalog(
                    base_url, key, client, expected_models=tuple(models.values()),
                ))
            except httpx.HTTPError as exc:
                group["transport_error"] = type(exc).__name__
            except ValueError:
                group["catalog_schema_error"] = True
        else:
            group["missing_key"] = True
        groups[family] = group
    return {
        "schema_version": "rq5-cloudrouter-grouped-readiness-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "catalog_url": url,
        "groups": groups,
        "inference_requests": 0,
        "billable_calls": 0,
        "ready_for_study_retry": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="https://api.zhizengzeng.com/v1")
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument("--cloudrouter-env", type=Path, help="Read only the CloudRouter catalog.")
    parser.add_argument(
        "--cloudrouter-grouped", action="store_true",
        help="Use the four model-family fields only when they contain CloudRouter-issued keys.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cloudrouter_grouped and args.cloudrouter_env is None:
        parser.error("--cloudrouter-grouped requires --cloudrouter-env.")
    if args.cloudrouter_env is not None:
        from scripts.run_rq5_siliconflow_compatibility_smoke import load_env

        config = load_env(args.cloudrouter_env)
        base_url = config.get("CLOUDROUTER_BASE_URL")
        key = config.get("CLOUDROUTER_API_KEY", "")
        if not base_url:
            parser.error("Fill CLOUDROUTER_BASE_URL in the local file.")
        if not args.cloudrouter_grouped and not key:
            parser.error("Fill CLOUDROUTER_API_KEY in the local file.")
        protocol_bytes = FROZEN_PROTOCOL.read_bytes()
        models = json.loads(protocol_bytes)["models"]
        try:
            with httpx.Client(timeout=15, trust_env=False) as client:
                if args.cloudrouter_grouped:
                    result = audit_cloudrouter_groups(base_url, config, client, models)
                else:
                    result = audit_cloudrouter_catalog(
                        base_url, key, client, expected_models=tuple(models.values()),
                    )
        except httpx.HTTPError as exc:
            parser.exit(1, f"CloudRouter catalog request failed ({type(exc).__name__}).\n")
        except ValueError:
            parser.exit(1, "CloudRouter base URL or catalog response could not be validated.\n")
        result["frozen_protocol_sha256"] = hashlib.sha256(protocol_bytes).hexdigest()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if args.cloudrouter_grouped:
            print(json.dumps({
                family: {
                    "http_status": check.get("models_status"),
                    "expected_model": check["expected_model"],
                    "listed": check.get("expected_models_present", {}).get(check["expected_model"]),
                }
                for family, check in result["groups"].items()
            }))
        else:
            print(json.dumps({
                k: result[k]
                for k in ("models_status", "expected_models_present", "inference_requests")
            }))
        return

    key = _load_secret(args.key_file)
    try:
        with httpx.Client(timeout=30.0) as client:
            result = audit(args.base_url, key, client)
    finally:
        key = ""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "models_status": result["models_status"],
                "all_expected_models_present": all(result["expected_models_present"].values()),
                "chat_options_status": result["chat_options_status"],
                "inference_requests": result["inference_requests"],
            }
        )
    )


if __name__ == "__main__":
    main()
