from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from tracecalib.config import load_yaml
from tracecalib.instrumentation.redaction import sha256_text
from tracecalib.instrumentation.uncertainty import (
    instrumentation_sample_count,
    sample_agreement,
)
from tracecalib.providers.chat_messages import mistral_alternating_messages


class ChatRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    max_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    n: int = Field(default=1, ge=1, le=4)
    stop: str | list[str] | None = None
    seed: int | None = None
    tracecalib_sample_uncertainty: bool = False


def _hash(value: object) -> str:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _append_jsonl(path: Path, value: dict[str, object], lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock, path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _text_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "\n".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        else:
            text = str(content)
        normalized.append({"role": role, "content": text})
    return normalized


def _apply_stops(text: str, stop: str | list[str] | None) -> str:
    stops = [stop] if isinstance(stop, str) else (stop or [])
    positions = [text.find(value) for value in stops if value and value in text]
    return text[: min(positions)] if positions else text


def _token_uncertainty(scores: object, generated: torch.Tensor) -> dict[str, float]:
    if not isinstance(scores, tuple) or not scores:
        return {}
    steps = min(len(scores), int(generated.shape[0]))
    token_logprobs: list[float] = []
    token_entropies: list[float] = []
    for index in range(steps):
        logits = scores[index][0].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        token_id = int(generated[index])
        token_logprobs.append(float(log_probs[token_id].item()))
        probabilities = torch.exp(log_probs)
        token_entropies.append(float(torch.special.entr(probabilities).sum().item()))
    if not all(torch.isfinite(torch.tensor(token_logprobs + token_entropies))):
        raise ValueError("Token uncertainty calculation produced a non-finite value")
    return {
        "mean_token_logprob": sum(token_logprobs) / len(token_logprobs),
        "mean_token_entropy": sum(token_entropies) / len(token_entropies),
    }


def create_app(args: argparse.Namespace) -> FastAPI:
    models = load_yaml("configs/models.yaml")["local_models"]
    spec = models[args.model_key]
    model_source = args.model_path or spec["model_id"]
    source_kwargs = {"local_files_only": True}
    if args.model_path is None:
        source_kwargs["revision"] = spec["revision"]
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_source, **source_kwargs)
    model_class = (
        AutoModelForImageTextToText
        if args.model_key == "gemma_3_12b_it"
        else AutoModelForCausalLM
    )
    model = model_class.from_pretrained(
        model_source,
        **source_kwargs,
        device_map="cuda:0",
        quantization_config=quantization,
        dtype=torch.bfloat16,
    )
    model.eval()
    generation_lock = threading.Lock()
    log_lock = threading.Lock()
    request_log = Path(args.request_log)
    served_name = args.served_model_name or spec["model_id"]

    provenance = {
        "schema_version": 1,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "model_key": args.model_key,
        "model_id": spec["model_id"],
        "served_model_name": served_name,
        "revision": spec["revision"],
        "model_source": str(model_source),
        "local_files_only": True,
        "quantization": "bitsandbytes_nf4_double_quant",
        "compute_dtype": "bfloat16",
        "transformers_model_class": model_class.__name__,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "context_tokens": args.context_tokens,
        "max_new_tokens_cap": args.max_new_tokens_cap,
        "request_log": str(request_log),
        "request_content_persisted": False,
        "record_token_uncertainty": args.record_token_uncertainty,
        "uncertainty_samples": args.uncertainty_samples,
        "uncertainty_temperature": args.uncertainty_temperature,
        "sample_uncertainty_scope": "explicit_frozen_checkpoint_probes_only",
        "chat_template_message_policy": (
            "merge_adjacent_roles_and_map_observations_to_user"
            if args.model_key == "mistral_7b_instruct_v03"
            else "native_roles"
        ),
    }
    provenance_path = Path(args.provenance_out)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    app = FastAPI(title="TraceCalib-SE offline local inference", version="1")

    @app.get("/healthz")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model": served_name,
            "revision": spec["revision"],
            "device": torch.cuda.get_device_name(0),
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": served_name, "object": "model", "owned_by": "local"}],
        }

    @app.post("/v1/chat/completions")
    def chat(request: ChatRequest) -> dict[str, object]:
        started = time.perf_counter()
        messages = _text_messages(request.messages)
        template_messages = messages
        message_normalization_changes = 0
        if args.model_key == "mistral_7b_instruct_v03":
            template_messages, message_normalization_changes = mistral_alternating_messages(
                messages
            )
        template_kwargs: dict[str, object] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if args.model_key == "qwen3_8b":
            template_kwargs["enable_thinking"] = False
        try:
            prompt = tokenizer.apply_chat_template(template_messages, **template_kwargs)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"chat template rejected input: {exc}"
            ) from exc
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        input_tokens = int(inputs.input_ids.shape[1])
        available = args.context_tokens - input_tokens
        max_new_tokens = min(request.max_tokens, args.max_new_tokens_cap, available)
        if max_new_tokens < 1:
            raise HTTPException(
                status_code=400,
                detail=f"context limit exceeded: input={input_tokens}, limit={args.context_tokens}",
            )

        choices: list[dict[str, object]] = []
        generated_contents: list[str] = []
        choice_metrics: list[dict[str, object]] = []
        total_output_tokens = 0
        primary_output_tokens = 0
        instrumentation_n = instrumentation_sample_count(
            request.n,
            args.uncertainty_samples,
            request.tracecalib_sample_uncertainty,
        )
        with generation_lock:
            for index in range(instrumentation_n):
                if request.seed is not None:
                    torch.manual_seed(request.seed + index)
                    torch.cuda.manual_seed_all(request.seed + index)
                effective_temperature = (
                    request.temperature if index < request.n else args.uncertainty_temperature
                )
                generation_args: dict[str, object] = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": tokenizer.eos_token_id,
                    "do_sample": effective_temperature > 0,
                }
                if effective_temperature > 0:
                    generation_args.update(
                        {"temperature": effective_temperature, "top_p": request.top_p}
                    )
                if args.record_token_uncertainty:
                    generation_args.update(
                        {"return_dict_in_generate": True, "output_scores": True}
                    )
                with torch.inference_mode():
                    output = model.generate(**inputs, **generation_args)
                sequences = output.sequences if hasattr(output, "sequences") else output
                generated = sequences[0, input_tokens:]
                total_output_tokens += int(generated.shape[0])
                if index < request.n:
                    primary_output_tokens += int(generated.shape[0])
                content = tokenizer.decode(generated, skip_special_tokens=True).strip()
                content = _apply_stops(content, request.stop)
                generated_contents.append(content)
                choices.append(
                    {
                        "index": index,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": (
                            "length" if int(generated.shape[0]) >= max_new_tokens else "stop"
                        ),
                    }
                )
                metrics: dict[str, object] = {"content_sha256": sha256_text(content)}
                if args.record_token_uncertainty:
                    metrics.update(_token_uncertainty(output.scores, generated))
                choice_metrics.append(metrics)

        measurement_indices = [0, *range(request.n, instrumentation_n)]
        agreement = sample_agreement(
            [generated_contents[index] for index in measurement_indices]
        )
        for metrics in choice_metrics:
            metrics.update(agreement)

        elapsed = time.perf_counter() - started
        _append_jsonl(
            request_log,
            {
                "captured_at_utc": datetime.now(UTC).isoformat(),
                "request_id": uuid.uuid4().hex,
                "model_key": args.model_key,
                "revision": spec["revision"],
                "messages_sha256": _hash(messages),
                "template_messages_sha256": _hash(template_messages),
                "message_normalization_changes": message_normalization_changes,
                "response_sha256": _hash([choice["message"] for choice in choices]),
                "input_tokens": input_tokens,
                "output_tokens": primary_output_tokens,
                "instrumentation_input_tokens": input_tokens * instrumentation_n,
                "instrumentation_output_tokens": total_output_tokens,
                "n": request.n,
                "instrumentation_n": instrumentation_n,
                "sample_uncertainty_requested": request.tracecalib_sample_uncertainty,
                "temperature": request.temperature,
                "latency_seconds": elapsed,
                "choice_metrics": choice_metrics,
            },
            log_lock,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_name,
            "choices": choices[: request.n],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": primary_output_tokens,
                "total_tokens": input_tokens + primary_output_tokens,
            },
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve an exact cached model via a local API")
    parser.add_argument(
        "model_key",
        choices=[
            "qwen3_8b",
            "mistral_7b_instruct_v03",
            "gemma_3_12b_it",
            "llama_3_1_8b_instruct",
        ],
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name")
    parser.add_argument("--model-path")
    parser.add_argument("--context-tokens", type=int, default=16384)
    parser.add_argument("--max-new-tokens-cap", type=int, default=1024)
    parser.add_argument("--request-log", default="artifacts/logs/local_server_requests.jsonl")
    parser.add_argument("--provenance-out", default="artifacts/local_server.json")
    parser.add_argument("--record-token-uncertainty", action="store_true")
    parser.add_argument("--uncertainty-samples", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--uncertainty-temperature", type=float, default=0.7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
