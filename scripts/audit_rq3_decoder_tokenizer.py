"""Check the structured token mask against the actual pinned Mistral tokenizer."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import torch
from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
from transformers import AutoTokenizer

from scripts import run_rq3_pro_v2_live_pair as gate
from scripts.serve_rq3_single_action import token_constraint
from tracecalib.control.rq3_single_action import decode_action


def audit(snapshot: Path):
    if snapshot.name != gate.REVISION:
        raise ValueError("Expected the frozen Mistral tokenizer revision")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    vocabulary = build_token_enforcer_tokenizer_data(tokenizer)
    prompt = tokenizer.encode("Return JSON.", add_special_tokens=True)
    target = json.dumps({"command": gate.COMMAND})
    token_ids = tokenizer.encode(target, add_special_tokens=False)
    constraint = token_constraint(vocabulary)
    for index, token in enumerate(token_ids):
        allowed = constraint(0, torch.tensor(prompt + token_ids[:index]))
        if tokenizer.eos_token_id in allowed or token not in allowed:
            raise RuntimeError(f"Known valid fixture was cut short at token {index}")
    if tokenizer.eos_token_id not in constraint(0, torch.tensor(prompt + token_ids)):
        raise RuntimeError("The valid structured action could not terminate")
    if decode_action(tokenizer.decode(token_ids), "stop") != gate.COMMAND:
        raise RuntimeError("The pinned tokenizer changed the command round-trip")
    return {
        "status": "PASS_PINNED_TOKEN_MASK",
        "model_revision": gate.REVISION,
        "checked_at_utc": gate.now(),
        "fixture_tokens": len(token_ids),
        "eos_only_after_complete_object": True,
        "inference_requests": 0,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("transformers", "lm-format-enforcer", "interegular")
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    flags = cli.parse_args()
    gate.write_json(flags.out, audit(flags.snapshot))
