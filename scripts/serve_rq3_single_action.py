"""Opt-in structured action serving that leaves the historical server bytes intact."""

from __future__ import annotations

from importlib.metadata import version
from unittest.mock import patch

import uvicorn
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_token_enforcer_tokenizer_data,
    build_transformers_prefix_allowed_tokens_fn,
)

from scripts import serve_local_openai as ordinary
from tracecalib.control.rq3_single_action import ACTION_SCHEMA, DECODER_VERSION


def token_constraint(tokenizer_data):
    return build_transformers_prefix_allowed_tokens_fn(
        tokenizer_data, JsonSchemaParser(ACTION_SCHEMA),
    )


def main() -> None:
    args = ordinary.parse_args()
    if args.model_key != "mistral_7b_instruct_v03" or args.model_path is None:
        raise ValueError("Structured RQ3 serving requires the pinned local Mistral snapshot")
    if args.record_token_uncertainty or args.uncertainty_samples != 1:
        raise ValueError("Constrained action scores cannot replace frozen uncertainty signals")
    if (version("lm-format-enforcer"), version("interegular")) != ("0.11.3", "0.3.3"):
        raise ValueError("Structured decoder dependency version mismatch")
    tokenizer = ordinary.AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)
    model_class = ordinary.AutoModelForCausalLM

    class SingleActionModel:
        __name__ = model_class.__name__

        @staticmethod
        def from_pretrained(*model_args, **model_kwargs):
            model = model_class.from_pretrained(*model_args, **model_kwargs)
            generate = model.generate

            def generate_action(**generation):
                return generate(
                    **generation, prefix_allowed_tokens_fn=token_constraint(tokenizer_data),
                )

            model.generate = generate_action
            return model

    with patch.object(ordinary, "AutoModelForCausalLM", SingleActionModel):
        app = ordinary.create_app(args)
    print(f"Action decoder {DECODER_VERSION}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
