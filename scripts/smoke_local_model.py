from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from tracecalib.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline 4-bit local-model inference smoke test")
    parser.add_argument(
        "model_key",
        choices=[
            "qwen3_8b",
            "mistral_7b_instruct_v03",
            "gemma_3_12b_it",
            "llama_3_1_8b_instruct",
        ],
    )
    parser.add_argument("--model-path")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    spec = load_yaml("configs/models.yaml")["local_models"][args.model_key]
    model_id = spec["model_id"]
    revision = spec["revision"]
    model_source = args.model_path or model_id
    source_kwargs = {"local_files_only": True}
    if args.model_path is None:
        source_kwargs["revision"] = revision
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        **source_kwargs,
    )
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
    load_seconds = time.perf_counter() - started

    messages = [{"role": "user", "content": "Reply with exactly: TRACE_SMOKE_OK"}]
    template_options = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if args.model_key == "qwen3_8b":
        template_options["enable_thinking"] = False
    text = tokenizer.apply_chat_template(messages, **template_options)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    generate_started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    generation_seconds = time.perf_counter() - generate_started
    generated_tokens = output[0, inputs.input_ids.shape[1] :]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    report = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS" if response == "TRACE_SMOKE_OK" else "FAIL_SENTINEL_MISMATCH",
        "model_key": args.model_key,
        "model_id": model_id,
        "revision": revision,
        "model_source": str(model_source),
        "local_files_only": True,
        "quantization": "bitsandbytes_nf4_double_quant",
        "compute_dtype": "bfloat16",
        "transformers_model_class": model_class.__name__,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "prompt_tokens": int(inputs.input_ids.shape[1]),
        "generated_tokens": int(generated_tokens.shape[0]),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "response": response,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
