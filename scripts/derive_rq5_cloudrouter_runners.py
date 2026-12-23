"""Derive the prospective adapters without changing historical runner sources."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from scripts.derive_rq5_api_main_agentless_runner import (
    CORE_SOURCE_SHA256,
    OUTER_SOURCE_SHA256,
    derive_core_source,
)
from scripts.derive_rq5_api_main_mini_runner import FROZEN_SOURCE_SHA256
from scripts.derive_rq5_siliconflow_runners import _replace, derive_agentless, derive_mini
from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes

MINI = "run_rq5_cloudrouter_mini.py"
AGENTLESS = "run_rq5_cloudrouter_agentless.py"
CORE = "run_rq5_cloudrouter_agentless_core.py"


def _shared(source: str) -> str:
    source = source.replace("siliconflow", "cloudrouter")
    source = _replace(source, "    key = _load_secret(args.key_file)\n", "    key = binding.key\n")
    key_arg = ('    parser.add_argument("--key-file", type=Path, '
               'default=Path.cwd().parent / "API Key.txt")\n')
    return _replace(source, key_arg, "")


def _mini(source: str) -> str:
    source = _shared(derive_mini(source))
    source = _replace(
        source, 'choices=["deepseek", "glm", "qwen"]',
        'choices=["openai", "anthropic", "deepseek", "google"]',
    )
    return _replace(
        source, '                    private_path=run_dir / f"probe_{index + 1}.json",\n',
        '                    private_path=run_dir / f"probe_{index + 1}.json",\n'
        '                    max_tokens=binding.probe_cap,\n',
    )


def _agentless(source: str) -> str:
    source = _shared(derive_agentless(source))
    source = _replace(
        source, 'FAMILIES = ("deepseek", "glm", "qwen")',
        'FAMILIES = ("openai", "anthropic", "deepseek", "google")',
    )
    source = _replace(
        source, '            request["max_tokens"] = self.server.primary_max_tokens\n',
        '            request["max_tokens"] = (self.server.ledger.cloudrouter.probe_cap if probe\n'
        '                                     else self.server.primary_max_tokens)\n',
    )
    return source


def derive(repo: Path, out: Path) -> dict[str, str]:
    sources = (
        ("run_rq5_api_mini_single.py", FROZEN_SOURCE_SHA256, MINI, _mini),
        ("run_rq5_api_agentless_single.py", OUTER_SOURCE_SHA256, AGENTLESS, _agentless),
        ("run_agentless_single.py", CORE_SOURCE_SHA256, CORE, derive_core_source),
    )
    derived = {}
    for name, expected, target, transform in sources:
        raw, _ = checked_bytes(repo / "scripts" / name, expected)
        source = transform(raw.decode("utf-8").replace("\r\n", "\n"))
        ast.parse(source)
        derived[target] = source.encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    for name, raw in derived.items():
        with (out / name).open("xb") as stream:
            stream.write(raw)
    return {name: hashlib.sha256(raw).hexdigest() for name, raw in derived.items()}
