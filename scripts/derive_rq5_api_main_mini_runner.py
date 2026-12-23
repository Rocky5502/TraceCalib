"""Derive the RQ5 API MAIN mini-SWE-agent runner from its frozen smoke source.

The smoke runner is hash-bound evidence and must never be edited.  This module
performs a small, audited set of exact source transformations and refuses to
emit a MAIN runner when the source or any expected transformation drifts.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path

FROZEN_SOURCE_SHA256 = "8bc2ed294ff82e55a2d7ced7b562aa634a3935bc178b5e1c74a434627006d739"


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"expected exactly one source match, found {count}: {old[:80]!r}")
    return source.replace(old, new, 1)


def derive_main_source(source: str) -> str:
    """Return a fail-closed MAIN runner without changing the frozen source."""
    replacements = [
        (
            'def _load_instance(dataset: Path, instance_id: str) -> dict[str, Any]:\n'
            '    rows = [\n'
            '        row for row in parquet.read_table(dataset).to_pylist() if row["instance_id"] == instance_id\n'
            '    ]\n'
            '    if len(rows) != 1:\n'
            '        raise SystemExit(f"Expected one frozen row for {instance_id}; found {len(rows)}")\n'
            '    return rows[0]\n',
            'def _load_instance(dataset: Path, instance_id: str) -> dict[str, Any]:\n'
            '    # Gold patches and outcome-bearing TEST columns are never read.\n'
            '    allowed = ["instance_id", "problem_statement", "repo", "base_commit", "version"]\n'
            '    rows = parquet.read_table(\n'
            '        dataset, columns=allowed, filters=[("instance_id", "=", instance_id)]\n'
            '    ).to_pylist()\n'
            '    if len(rows) != 1:\n'
            '        raise SystemExit(f"Expected one frozen row for {instance_id}; found {len(rows)}")\n'
            '    return rows[0]\n',
        ),
        (
            'parser = argparse.ArgumentParser(description="Run one frozen RQ5 API mini-SWE-agent smoke")',
            'parser = argparse.ArgumentParser(description="Run one manifest-validated RQ5 API MAIN mini-SWE-agent cell")',
        ),
        (
            'default=Path("artifacts/private/rq5_api/agent_smoke")',
            'default=Path("artifacts/private/rq5_api/main")',
        ),
        (
            '    smoke_scope = frozen.get("agent_smoke", {})\n'
            '    if args.instance_id != smoke_scope.get("instance_id") or args.condition != "clean":\n'
            '        raise SystemExit("Requested cell is outside the frozen agent-smoke scope")\n',
            '    main_scope = frozen.get("main_scope", {})\n'
            '    if (\n'
            '        args.instance_id not in main_scope.get("instance_ids", [])\n'
            '        or args.condition not in main_scope.get("conditions", [])\n'
            '    ):\n'
            '        raise SystemExit("Requested cell is outside the derived frozen MAIN scope")\n',
        ),
        (
            '            exact_model_id=exact_model,\n            **config["model"],',
            '            exact_model_id=exact_model,\n'
            '            accepted_model_ids=frozen.get("accepted_returned_model_ids", {}).get(\n'
            '                args.family, [exact_model]\n'
            '            ),\n'
            '            **config["model"],',
        ),
        (
            '                    private_path=run_dir / f"probe_{index + 1}.json",\n',
            '                    private_path=run_dir / f"probe_{index + 1}.json",\n'
            '                    accepted_model_ids=frozen.get("accepted_returned_model_ids", {}).get(\n'
            '                        args.family, [exact_model]\n'
            '                    ),\n'
            '                    phase="api_main_probe",\n',
        ),
        (
            '        "private_secret_scan_pass": all(\n',
            '        "test_outcomes_read": False,\n'
            '        "runner_scope": "rq5_api_main",\n'
            '        "private_secret_scan_pass": all(\n',
        ),
    ]
    result = source
    for old, new in replacements:
        result = _replace_once(result, old, new)

    result = result.replace("smoke_ceiling_cny", "main_ceiling_cny")
    result = result.replace("smoke_spend", "main_spend")
    result = result.replace('startswith("agent_smoke")', 'startswith("api_main")')
    result = result.replace("RQ5_API_AGENT_SMOKE_BUDGET_GUARD", "RQ5_API_MAIN_BUDGET_GUARD")
    result = result.replace('phase="agent_smoke_primary"', 'phase="api_main_primary"')
    result = result.replace('phase: str = "agent_smoke_probe"', 'phase: str = "api_main_probe"')
    result = result.replace('row.get("phase") == "agent_smoke_primary"', 'row.get("phase") == "api_main_primary"')
    result = result.replace('main_ceiling_cny=float(smoke_scope["hard_ceiling_cny"])', 'main_ceiling_cny=float(frozen["budget"]["hard_ceiling_cny"])')

    result = _replace_once(
        result,
        '        self.exact_model_id = exact_model_id\n        self.physical_attempt = 0',
        '        self.exact_model_id = exact_model_id\n'
        '        self.accepted_model_ids = set(kwargs.pop("accepted_model_ids", [exact_model_id]))\n'
        '        self.physical_attempt = 0',
    )
    result = result.replace(
        'exact_match = returned_model == self.exact_model_id',
        'exact_match = returned_model in self.accepted_model_ids',
    )
    result = _replace_once(
        result,
        '    phase: str = "api_main_probe",\n) -> tuple[float, int, int, str]:',
        '    phase: str = "api_main_probe",\n'
        '    accepted_model_ids: list[str] | None = None,\n'
        ') -> tuple[float, int, int, str]:',
    )
    result = result.replace(
        '            if returned != model:\n                raise RuntimeError("MODEL_ID_MISMATCH")',
        '            if returned not in set(accepted_model_ids or [model]):\n'
        '                raise RuntimeError("MODEL_ID_MISMATCH")',
    )
    forbidden = ("agent_smoke_primary", "agent_smoke_probe", "smoke_scope")
    if any(token in result for token in forbidden):
        raise ValueError("smoke-only token survived MAIN runner derivation")
    ast.parse(result)
    return result


def derive_file(source_path: Path, output_path: Path) -> str:
    actual = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if actual != FROZEN_SOURCE_SHA256:
        raise ValueError("frozen smoke runner SHA-256 mismatch")
    source = source_path.read_text(encoding="utf-8")
    result = derive_main_source(source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result, encoding="utf-8")
    return hashlib.sha256(output_path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("scripts/run_rq5_api_mini_single.py")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(derive_file(args.source, args.output))


if __name__ == "__main__":
    main()
