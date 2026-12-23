"""Derive outcome-blind RQ5 API MAIN Agentless runners from reviewed sources."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path

OUTER_SOURCE_SHA256 = "0b0dc72de04b063e9279dc03df8f9a84e765a31538a4f0e0a567fc177ce662da"
CORE_SOURCE_SHA256 = "54a291a77d7be5a5f033070bd4784c3325d85ef20de1dcbe8e109fe2dbbd499e"


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"expected exactly one source match, found {count}: {old[:80]!r}")
    return source.replace(old, new, 1)


def derive_core_source(source: str) -> str:
    old = (
        'def _load_instance(dataset: Path, instance_id: str) -> dict[str, Any]:\n'
        '    rows = [\n'
        '        row\n'
        '        for row in parquet.read_table(dataset).to_pylist()\n'
        '        if row["instance_id"] == instance_id\n'
        '    ]\n'
        '    if len(rows) != 1:\n'
        '        raise SystemExit(f"Expected one frozen row for {instance_id}; found {len(rows)}")\n'
        '    return rows[0]\n'
    )
    new = (
        'def _load_instance(dataset: Path, instance_id: str) -> dict[str, Any]:\n'
        '    # Gold patches and outcome-bearing TEST columns are never read.\n'
        '    allowed = ["instance_id", "problem_statement", "repo", "base_commit", "version"]\n'
        '    rows = parquet.read_table(\n'
        '        dataset, columns=allowed, filters=[("instance_id", "=", instance_id)]\n'
        '    ).to_pylist()\n'
        '    if len(rows) != 1:\n'
        '        raise SystemExit(f"Expected one frozen row for {instance_id}; found {len(rows)}")\n'
        '    return rows[0]\n'
    )
    result = _replace_once(source, old, new)
    ast.parse(result)
    return result


def derive_outer_source(source: str) -> str:
    result = _replace_once(
        source,
        "from scripts.run_rq5_api_mini_single import ApiLedger, _load_secret, _sha256_text",
        "from run_rq5_api_main_mini_single import ApiLedger, _load_secret, _sha256_text",
    )
    result = _replace_once(
        result,
        '    deepseek_thinking_disabled: bool\n',
        '    deepseek_thinking_disabled: bool\n'
        '    accepted_model_ids: set[str]\n'
        '    primary_max_tokens: int\n',
    )
    result = result.replace("agent_smoke_agentless_probe", "api_main_agentless_probe")
    result = result.replace("agent_smoke_agentless_primary", "api_main_agentless_primary")
    result = result.replace('"api_agentless_smoke": True', '"api_agentless_main": True')
    result = _replace_once(
        result,
        ') -> int:\n    rows: list[dict[str, Any]] = []\n',
        ') -> int:\n'
        '    if not source.is_file():\n'
        '        destination.write_text("", encoding="utf-8")\n'
        '        return 0\n'
        '    rows: list[dict[str, Any]] = []\n',
    )
    result = result.replace(
        'request["max_tokens"] = 4096 if self.server.family == "deepseek" else 1024',
        'request["max_tokens"] = (\n'
        '                4096 if self.server.family == "deepseek" and probe\n'
        '                else self.server.primary_max_tokens\n'
        '            )',
    )
    result = result.replace(
        "exact_match = returned == self.server.exact_model",
        "exact_match = returned in self.server.accepted_model_ids",
    )
    result = _replace_once(
        result,
        '    parser = argparse.ArgumentParser(description="Run one frozen non-TEST Agentless API smoke")\n'
        '    parser.add_argument("family", choices=FAMILIES)\n',
        '    parser = argparse.ArgumentParser(description="Run one frozen RQ5 API MAIN Agentless cell")\n'
        '    parser.add_argument("family", choices=FAMILIES)\n'
        '    parser.add_argument("--run-id", required=True)\n'
        '    parser.add_argument("--instance-id", required=True)\n'
        '    parser.add_argument(\n'
        '        "--condition",\n'
        '        choices=["clean", "ambiguous_specification", "retrieval_degradation"],\n'
        '        required=True,\n'
        '    )\n'
        '    parser.add_argument("--core-runner", type=Path, required=True)\n',
    )
    result = result.replace(
        'default=Path("artifacts/private/rq5_api/agentless_smoke")',
        'default=Path("artifacts/private/rq5_api/main")',
    )
    result = result.replace(
        'default=Path("artifacts/frozen/rq5_api_agentless_smoke_protocol.json")',
        'default=Path("artifacts/frozen/rq5_api_execution_protocol.json")',
    )
    result = _replace_once(
        result,
        '    parser.add_argument(\n'
        '        "--deepseek-thinking-disabled-amendment",\n'
        '        type=Path,\n'
        '        help="Frozen approved amendment; valid only for the DeepSeek family.",\n'
        '    )\n',
        "",
    )
    old_scope = (
        '    task_id = str(frozen["scope"]["instance_id"])\n'
        '    exact_model = str(frozen["models"][args.family])\n'
        '    amendment: dict[str, Any] | None = None\n'
        '    if args.deepseek_thinking_disabled_amendment:\n'
        '        if args.family != "deepseek":\n'
        '            raise SystemExit("DeepSeek thinking amendment cannot be applied to another family")\n'
        '        amendment = json.loads(\n'
        '            args.deepseek_thinking_disabled_amendment.read_text(encoding="utf-8")\n'
        '        )\n'
        '        if (\n'
        '            amendment.get("status") != "FROZEN_APPROVED"\n'
        '            or amendment.get("frozen_model_id") != exact_model\n'
        '            or amendment.get("request_body") != {"thinking": {"type": "disabled"}}\n'
        '        ):\n'
        '            raise SystemExit("DeepSeek thinking amendment is absent, invalid, or mismatched")\n'
        '    run_id = f"rq5-api-agentless-smoke-{args.family}-{task_id}"\n'
    )
    new_scope = (
        '    task_id = args.instance_id\n'
        '    main_scope = frozen.get("main_scope", {})\n'
        '    if (\n'
        '        task_id not in main_scope.get("instance_ids", [])\n'
        '        or args.condition not in main_scope.get("conditions", [])\n'
        '    ):\n'
        '        raise SystemExit("Requested cell is outside the derived frozen MAIN scope")\n'
        '    exact_model = str(frozen["models"][args.family])\n'
        '    accepted_model_ids = set(\n'
        '        frozen.get("accepted_returned_model_ids", {}).get(args.family, [exact_model])\n'
        '    )\n'
        '    amendment = (\n'
        '        {"amendment_id": "RQ5-API-MAIN-DEEPSEEK-THINKING-DISABLED",\n'
        '         "request_body": {"thinking": {"type": "disabled"}}}\n'
        '        if args.family == "deepseek" else None\n'
        '    )\n'
        '    run_id = args.run_id\n'
    )
    result = _replace_once(result, old_scope, new_scope)
    result = result.replace("terminal smoke record", "terminal MAIN record")
    result = result.replace('condition="clean"', "condition=args.condition")
    result = result.replace(
        'global_ceiling_cny=float(frozen["safety_guard_cny"]),\n'
        '        smoke_ceiling_cny=float(frozen["safety_guard_cny"]),',
        'global_ceiling_cny=float(frozen["budget"]["hard_ceiling_cny"]),\n'
        '        main_ceiling_cny=float(frozen["budget"]["hard_ceiling_cny"]),',
    )
    result = result.replace('str(frozen["gateway_base_url"])', 'str(frozen["gateway"]["base_url"])')
    result = _replace_once(
        result,
        '    proxy.deepseek_thinking_disabled = amendment is not None\n',
        '    proxy.deepseek_thinking_disabled = amendment is not None\n'
        '    proxy.accepted_model_ids = accepted_model_ids\n'
        '    proxy.primary_max_tokens = int(frozen["request_contract"]["max_tokens"])\n',
    )
    result = result.replace('        "scripts/run_agentless_single.py",', '        str(args.core_runner),')
    result = result.replace('        "clean",\n        "--max-samples",', '        args.condition,\n        "--max-samples",')
    result = result.replace(
        '        args.condition,\n        "--max-samples",',
        '        args.condition,\n'
        '        "--condition-manifest",\n'
        '        "artifacts/study_condition_manifest.amendment02.json",\n'
        '        "--max-samples",',
    )
    result = result.replace(
        'if any(row.get("returned_model") != exact_model for row in valid_rows):',
        'if any(row.get("returned_model") not in accepted_model_ids for row in valid_rows):',
    )
    result = result.replace(
        '    reasons: list[str] = []\n'
        '    if completed.returncode != 0:\n'
        '        reasons.append(f"core_wrapper_exit_{completed.returncode}")\n'
        '    if not primary_rows:\n'
        '        reasons.append("no_valid_primary_response")\n'
        '    if len(probe_rows) != 4:\n'
        '        reasons.append(f"confidence_probes_{len(probe_rows)}_of_4")\n'
        '    if event_count == 0:\n'
        '        reasons.append("empty_normalized_trace")\n',
        '    reasons: list[str] = []\n'
        '    technical_exclusion = status == "protocol_exclusion"\n'
        '    if completed.returncode != 0 and not technical_exclusion:\n'
        '        reasons.append(f"core_wrapper_exit_{completed.returncode}")\n'
        '    if not technical_exclusion and not primary_rows:\n'
        '        reasons.append("no_valid_primary_response")\n'
        '    if not technical_exclusion and len(probe_rows) != 4:\n'
        '        reasons.append(f"confidence_probes_{len(probe_rows)}_of_4")\n'
        '    if not technical_exclusion and event_count == 0:\n'
        '        reasons.append("empty_normalized_trace")\n',
    )
    result = result.replace(
        '    if status != "completed_valid_agent_failure" and not black_box_compatibility_recovery:\n',
        '    if (\n'
        '        not technical_exclusion\n'
        '        and status != "completed_valid_agent_failure"\n'
        '        and not black_box_compatibility_recovery\n'
        '    ):\n',
    )
    result = result.replace(
        '    final_status = "completed_valid_agent_failure" if not reasons else "invalid_trace"\n',
        '    final_status = (\n'
        '        "protocol_exclusion"\n'
        '        if technical_exclusion\n'
        '        else (\n'
        '            "provider_failure"\n'
        '            if not primary_rows\n'
        '            and any(row.get("status") == "INFRASTRUCTURE_FAILURE" for row in rows)\n'
        '            else ("completed_valid_agent_failure" if not reasons else "invalid_trace")\n'
        '        )\n'
        '    )\n',
    )
    result = _replace_once(
        result,
        '        "private_secret_scan_pass": secret_free,\n',
        '        "private_secret_scan_pass": secret_free,\n'
        '        "test_outcomes_read": False,\n'
        '        "runner_scope": "rq5_api_main",\n',
    )
    result = result.replace(
        '"artifact": str(args.deepseek_thinking_disabled_amendment),',
        '"artifact": "derived execution contract",',
    )
    forbidden = ("agent_smoke_agentless", "api_agentless_smoke")
    if any(token in result for token in forbidden):
        raise ValueError("smoke-only token survived Agentless MAIN runner derivation")
    ast.parse(result)
    return result


def _write_verified(source: Path, expected_hash: str, output: Path, transform: object) -> str:
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != expected_hash:
        raise ValueError(f"source SHA-256 mismatch: {source}")
    result = transform(source.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result, encoding="utf-8")
    return hashlib.sha256(output.read_bytes()).hexdigest()


def derive_files(outer_source: Path, core_source: Path, output_dir: Path) -> dict[str, str]:
    return {
        "outer": _write_verified(
            outer_source,
            OUTER_SOURCE_SHA256,
            output_dir / "run_rq5_api_main_agentless_single.py",
            derive_outer_source,
        ),
        "core": _write_verified(
            core_source,
            CORE_SOURCE_SHA256,
            output_dir / "run_rq5_api_main_agentless_core.py",
            derive_core_source,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        derive_files(
            Path("scripts/run_rq5_api_agentless_single.py"),
            Path("scripts/run_agentless_single.py"),
            args.output_dir,
        )
    )


if __name__ == "__main__":
    main()
