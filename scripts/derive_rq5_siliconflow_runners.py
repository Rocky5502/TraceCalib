"""Derive the two SiliconFlow adapter runners from the reviewed RQ5 wrappers."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from scripts.derive_rq5_api_main_agentless_runner import (
    CORE_SOURCE_SHA256,
    OUTER_SOURCE_SHA256,
    derive_core_source,
    derive_outer_source,
)
from scripts.derive_rq5_api_main_mini_runner import FROZEN_SOURCE_SHA256, derive_main_source
from scripts.freeze_rq5_siliconflow_tranche01 import checked_bytes

MINI = "run_rq5_siliconflow_mini.py"
AGENTLESS = "run_rq5_siliconflow_agentless.py"
CORE = "run_rq5_siliconflow_agentless_core.py"
WIRING_IMPORT = (
    "from scripts.rq5_siliconflow_agent_wiring import bind_transport, guarded_response\n"
)


def _replace(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Expected one reviewed adapter anchor: {old[:60]!r}")
    return source.replace(old, new, 1)


def _shared(source: str, agent: str, run_id: str, task_id: str) -> str:
    source = _replace(source, "import httpx\n", "import httpx\n\n" + WIRING_IMPORT)
    source = _replace(
        source,
        '    exact_model = str(frozen["models"][args.family])\n',
        '    exact_model = str(frozen["models"][args.family])\n'
        f"    binding = bind_transport(frozen, {run_id}, {task_id}, "
        f'args.condition, "{agent}", exact_model)\n',
    )
    return source.replace("zhizengzeng_gateway/", "siliconflow/").replace(
        "gateway-id@", "siliconflow-id@"
    )


def derive_mini(source: str) -> str:
    source = _shared(
        derive_main_source(source), "mini_swe_agent", "args.run_id", "args.instance_id"
    )
    source = _replace(
        source,
        'choices=["openai", "anthropic", "deepseek", "google"]',
        'choices=["deepseek", "glm", "qwen"]',
    )
    source = _replace(
        source,
        "from tracecalib.pilot.conditions import CONDITIONS, apply_condition, "
        "load_condition_manifest",
        "from tracecalib.pilot.conditions import (\n"
        "    CONDITIONS, apply_condition, load_condition_manifest, retrieval_parameters,\n"
        ")",
    )
    apply = (
        "    instance, condition_metadata = "
        "apply_condition(instance, args.condition, condition_manifest)\n"
    )
    source = _replace(
        source,
        apply,
        apply + '    degradation = retrieval_parameters(condition_metadata, "mini_swe_agent")\n'
        '    effective_step_limit = int(\n'
        '        degradation.get("step_limit", frozen["main_scope"]["step_limit"])\n'
        '    )\n',
    )
    source = _replace(
        source,
        '"step_limit": int(frozen["main_scope"]["step_limit"]),',
        '"step_limit": effective_step_limit,',
    )
    source = _replace(
        source,
        '        "condition_metadata": condition_metadata,\n',
        '        "condition_metadata": condition_metadata,\n'
        '        "effective_step_limit": effective_step_limit,\n',
    )
    source = _replace(
        source,
        """            response = litellm.completion(
                model=self.config.model_name,
                messages=messages,
                **(self.config.model_kwargs | kwargs),
            )""",
        """            response = litellm.ModelResponse(
                **self.audit_ledger.siliconflow.complete(messages, self.exact_model_id)
            )""",
    )
    start = source.index("            with httpx.Client(timeout=180.0) as client:")
    end = source.index("            data = response.json()", start)
    source = (
        source[:start]
        + ("            response = guarded_response(ledger.siliconflow, payload)\n")
        + source[end:]
    )
    source = _replace(
        source,
        "    requested_at = datetime.now(UTC)\n",
        "    ledger.siliconflow = binding\n    requested_at = datetime.now(UTC)\n",
    )
    source = _replace(
        source,
        '    os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "3"\n',
        '    os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "1"\n',
    )
    # The SQLite reservation is the budget guard. The legacy CSV describes trace calls.
    start = source.index("        approximate_input = ")
    end = source.index("\n    def append(", start)
    source = source[:start] + "        return\n" + source[end:]
    source = _replace(source, '"runner_scope": "rq5_api_main"', '"runner_scope": "rq5_siliconflow"')
    ast.parse(source)
    return source


def derive_agentless(source: str) -> str:
    source = _shared(derive_outer_source(source), "agentless", "args.run_id", "task_id")
    source = _replace(
        source, "from run_rq5_api_main_mini_single import ", f"from {Path(MINI).stem} import "
    )
    source = _replace(
        source,
        'FAMILIES = ("openai", "anthropic", "deepseek", "google")',
        'FAMILIES = ("deepseek", "glm", "qwen")',
    )
    source = _replace(
        source,
        '            request["model"] = self.server.exact_model\n',
        '            if request.get("model") != self.server.exact_model:\n'
        '                raise ValueError("Unexpected Agentless model")\n',
    )
    start = source.index('            request["max_tokens"] = (')
    end = source.index('            request.pop("seed", None)', start)
    source = (
        source[:start]
        + '            request["max_tokens"] = self.server.primary_max_tokens\n'
        + source[end:]
    )
    start = source.index("    amendment = (")
    end = source.index("    run_id = args.run_id\n", start)
    source = source[:start] + "    amendment = None\n" + source[end:]
    start = source.index("                with httpx.Client(timeout=180.0) as client:")
    end = source.index("                last_status = response.status_code", start)
    source = (
        source[:start]
        + ("                response = guarded_response(self.server.ledger.siliconflow, request)\n")
        + source[end:]
    )
    source = _replace(
        source,
        "    proxy.ledger = ledger\n",
        "    ledger.siliconflow = binding\n    proxy.ledger = ledger\n",
    )
    source = _replace(source, '"runner_scope": "rq5_api_main"', '"runner_scope": "rq5_siliconflow"')
    ast.parse(source)
    return source


def derive(repo: Path, output: Path) -> dict[str, str]:
    sources = (
        ("run_rq5_api_mini_single.py", FROZEN_SOURCE_SHA256, MINI, derive_mini),
        ("run_rq5_api_agentless_single.py", OUTER_SOURCE_SHA256, AGENTLESS, derive_agentless),
        ("run_agentless_single.py", CORE_SOURCE_SHA256, CORE, derive_core_source),
    )
    derived = {}
    for filename, expected, result, transform in sources:
        raw, _ = checked_bytes(repo / "scripts" / filename, expected)
        derived[result] = transform(raw.decode().replace("\r\n", "\n")).encode()
    output.mkdir(parents=True, exist_ok=True)
    for path, data in derived.items():
        with (output / path).open("xb") as handle:
            handle.write(data)
    return {path: hashlib.sha256(data).hexdigest() for path, data in derived.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(derive(Path.cwd(), args.out), sort_keys=True))


if __name__ == "__main__":
    main()
