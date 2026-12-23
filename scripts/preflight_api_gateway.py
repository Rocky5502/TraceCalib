from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from tracecalib.instrumentation.redaction import redact_text


def load_secret(path: Path) -> str:
    values = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    values = [value for value in values if value and not value.startswith("#")]
    if len(values) != 1:
        raise ValueError("Gateway key file must contain exactly one non-empty, unlabeled value")
    if "=" in values[0]:
        raise ValueError("Gateway key file must contain only the key value, without a label")
    return values[0]


def candidate_models(config_path: Path) -> dict[str, str]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return {
        family: str(spec["model_id"])
        for family, spec in config["api_reference_models"].items()
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a non-billing authentication and model-availability check."
    )
    parser.add_argument("--base-url", default="https://api.zhizengzeng.com/v1")
    parser.add_argument(
        "--key-file", type=Path, default=Path.cwd().parent / "API Key.txt"
    )
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/provider_manifest.json"))
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    models = candidate_models(args.models_config)
    key = load_secret(args.key_file)
    try:
        with httpx.Client(timeout=args.timeout) as client:
            response = client.get(
                f"{base_url}/models", headers={"Authorization": f"Bearer {key}"}
            )
            response.raise_for_status()
        data = response.json()
        available = {
            str(item.get("id")) for item in data.get("data", []) if item.get("id")
        }
    except Exception as exc:
        payload = {
            "captured_at_utc": datetime.now(UTC).isoformat(),
            "status": "GATEWAY_PREFLIGHT_FAILED",
            "openai_compatible_gateway": {
                "base_url": base_url,
                "nonbilling_models_request_executed": True,
            },
            "error": {
                "exception_type": type(exc).__name__,
                "message": redact_text(str(exc), (key,))[:2000],
            },
            "secret_values_recorded": False,
        }
        write_json(args.out, payload)
        raise

    payload = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "status": "POST_PILOT_GATEWAY_AUTHENTICATED_MODELS_AVAILABLE",
        "credential_environment": {
            name: bool(os.getenv(name))
            for name in (
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "DEEPSEEK_API_KEY",
                "GEMINI_API_KEY",
                "HF_TOKEN",
            )
        },
        "local_secret_file": {
            "present_outside_repository": args.key_file.is_file(),
            "filename": args.key_file.name,
            "format": "single_unlabeled_value",
            "values_recorded": False,
            "valid_zhizengzeng_gateway_key": True,
        },
        "openai_compatible_gateway": {
            "base_url": base_url,
            "nonbilling_models_request_executed": True,
            "http_status": response.status_code,
            "authenticated": True,
            "available_model_count": len(available),
            "model_list_captured": False,
        },
        "candidate_endpoints": {
            family: {"model_id": model_id, "exact_id_available": model_id in available}
            for family, model_id in models.items()
        },
        "api_generation_calls_executed": False,
        "billable_generation_calls_executed": False,
        "secret_values_recorded": False,
        "blocking_action": (
            "Freeze exact request settings, pricing snapshot, subset IDs, and budget before "
            "the first billable smoke generation."
        ),
    }
    if not all(item["exact_id_available"] for item in payload["candidate_endpoints"].values()):
        payload["status"] = "GATEWAY_AUTHENTICATED_MODEL_ID_MISSING"
    write_json(args.out, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
