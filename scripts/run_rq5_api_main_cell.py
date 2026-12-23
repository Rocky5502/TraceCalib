"""Execute one manifest-bound RQ5 API MAIN cell.

Mini-SWE-agent MAIN cells are supported. Agentless remains fail-closed until its
smoke-only proxy wrapper is generalized without changing the frozen contract.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

_DERIVER_PATH = Path(__file__).with_name("derive_rq5_api_main_mini_runner.py")
_DERIVER_SPEC = importlib.util.spec_from_file_location("rq5_api_main_mini_deriver", _DERIVER_PATH)
if _DERIVER_SPEC is None or _DERIVER_SPEC.loader is None:
    raise RuntimeError("could not load the RQ5 API MAIN mini runner deriver")
_DERIVER = importlib.util.module_from_spec(_DERIVER_SPEC)
_DERIVER_SPEC.loader.exec_module(_DERIVER)
derive_file = _DERIVER.derive_file

_AGENTLESS_DERIVER_PATH = Path(__file__).with_name("derive_rq5_api_main_agentless_runner.py")
_AGENTLESS_DERIVER_SPEC = importlib.util.spec_from_file_location(
    "rq5_api_main_agentless_deriver", _AGENTLESS_DERIVER_PATH
)
if _AGENTLESS_DERIVER_SPEC is None or _AGENTLESS_DERIVER_SPEC.loader is None:
    raise RuntimeError("could not load the RQ5 API MAIN Agentless runner deriver")
_AGENTLESS_DERIVER = importlib.util.module_from_spec(_AGENTLESS_DERIVER_SPEC)
_AGENTLESS_DERIVER_SPEC.loader.exec_module(_AGENTLESS_DERIVER)
derive_agentless_files = _AGENTLESS_DERIVER.derive_files


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def select_cell(tranche: dict[str, Any], protocol: dict[str, Any], run_id: str) -> dict[str, Any]:
    matches = [cell for cell in tranche.get("cells", []) if cell.get("run_id") == run_id]
    if len(matches) != 1:
        raise ValueError("run ID is absent or duplicated in the frozen tranche")
    cell = matches[0]
    canonical = [row for row in protocol.get("cells", []) if row.get("run_id") == run_id]
    if len(canonical) != 1 or canonical[0] != cell:
        raise ValueError("tranche cell differs from the canonical protocol")
    if cell.get("agent") not in {"mini_swe_agent", "agentless"}:
        raise ValueError("unknown RQ5 API agent")
    return cell


def build_execution_contract(
    base: dict[str, Any], protocol: dict[str, Any], tranche: dict[str, Any]
) -> dict[str, Any]:
    if base.get("status") != "FROZEN":
        raise ValueError("shared API execution contract is not frozen")
    if tranche.get("protocol_sha256") is None:
        raise ValueError("tranche lacks its canonical protocol binding")
    contract = copy.deepcopy(base)
    contract["protocol_id"] = protocol["protocol_id"]
    contract["models"] = protocol["models"]
    contract["accepted_returned_model_ids"] = protocol.get("accepted_returned_model_ids") or {}
    contract["derived_for_tranche"] = tranche["tranche_id"]
    contract["derived_contract_is_scientific_amendment"] = False
    contract["main_scope"]["instance_ids"] = sorted(
        {str(cell["instance_id"]) for cell in protocol["cells"] if cell.get("slice") == "primary"}
    )
    contract["main_scope"]["conditions"] = list(protocol["conditions"])
    contract["main_scope"]["agent"] = "mini_swe_agent_or_agentless_per_manifest"
    contract["budget"]["hard_ceiling_cny"] = 424.96
    contract["request_contract"]["max_tokens"] = int(protocol["request_contract"]["max_tokens"])
    contract["request_contract"]["stream"] = bool(protocol["request_contract"]["stream"])
    return contract


def build_mini_command(
    runner: Path,
    cell: dict[str, Any],
    contract: Path,
    output_root: Path,
    key_file: Path,
    ledger: Path,
    *,
    repo_root: Path,
    wsl_distro: str,
) -> list[str]:
    return [
        "wsl.exe",
        "-d",
        wsl_distro,
        "--cd",
        _wsl_path(repo_root),
        "--exec",
        "env",
        "PYTHONPATH=src",
        ".venv-agents-wsl/bin/python",
        _wsl_path(runner),
        str(cell["instance_id"]),
        str(cell["family"]),
        "--run-id",
        str(cell["run_id"]),
        "--condition",
        str(cell["condition"]),
        "--freeze",
        _wsl_path(contract),
        "--output-root",
        _wsl_path(output_root),
        "--key-file",
        _wsl_path(key_file),
        "--ledger",
        _wsl_path(ledger),
    ]


def _wsl_path(path: Path) -> str:
    absolute = path.resolve()
    drive = absolute.drive.rstrip(":").lower()
    if len(drive) != 1 or not drive.isalpha():
        raise ValueError(f"cannot map path into WSL: {absolute}")
    relative = absolute.as_posix()[3:]
    return f"/mnt/{drive}/{relative}"


def build_agentless_command(
    runner: Path,
    core_runner: Path,
    cell: dict[str, Any],
    contract: Path,
    output_root: Path,
    key_file: Path,
    ledger: Path,
    *,
    repo_root: Path,
    wsl_distro: str,
) -> list[str]:
    return [
        "wsl.exe",
        "-d",
        wsl_distro,
        "--cd",
        _wsl_path(repo_root),
        "--exec",
        "env",
        "PYTHONPATH=src",
        ".venv-agents-wsl/bin/python",
        _wsl_path(runner),
        str(cell["family"]),
        "--run-id",
        str(cell["run_id"]),
        "--instance-id",
        str(cell["instance_id"]),
        "--condition",
        str(cell["condition"]),
        "--core-runner",
        _wsl_path(core_runner),
        "--freeze",
        _wsl_path(contract),
        "--output-root",
        _wsl_path(output_root),
        "--key-file",
        _wsl_path(key_file),
        "--ledger",
        _wsl_path(ledger),
    ]


def governed_return_code(returncode: int, run_record: Path) -> int:
    if returncode == 0 or not run_record.is_file():
        return returncode
    status = str(_load(run_record).get("status"))
    if status in {"protocol_exclusion", "duplicate_or_leakage_exclusion"}:
        return 0
    return returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capabilities", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--tranche", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--base-execution-contract",
        type=Path,
        default=Path("artifacts/frozen/rq5_api_execution_protocol.json"),
    )
    parser.add_argument("--key-file", type=Path, default=Path.cwd().parent / "API Key.txt")
    parser.add_argument(
        "--ledger", type=Path, default=Path("artifacts/analysis/rq5_api/api_cost_ledger.csv")
    )
    parser.add_argument("--wsl-distro", default="Ubuntu-24.04")
    args = parser.parse_args()

    if args.capabilities:
        print(
            json.dumps(
                {
                    "schema_version": "rq5-api-main-handler-capabilities-v1",
                    "mini_swe_agent": "READY",
                    "agentless": "READY",
                    "billable_calls": 0,
                }
            )
        )
        return
    if not all((args.run_id, args.tranche, args.protocol, args.output_root)):
        raise ValueError("run ID, tranche, protocol, and output root are required")
    assert args.tranche is not None
    assert args.protocol is not None
    assert args.output_root is not None
    assert args.run_id is not None

    tranche = _load(args.tranche)
    protocol = _load(args.protocol)
    cell = select_cell(tranche, protocol, args.run_id)
    run_dir = args.output_root / args.run_id
    if (run_dir / "run_record.json").is_file():
        raise SystemExit("refusing to overwrite terminal RQ5 API MAIN cell")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit("partial RQ5 API MAIN cell requires governance before retry")
    if not args.key_file.is_file():
        raise SystemExit("private gateway key file is absent")

    contract = build_execution_contract(_load(args.base_execution_contract), protocol, tranche)
    runner_dir = args.output_root / "_derived_runners"
    runner_path = runner_dir / "run_rq5_api_main_mini_single.py"
    runner_hash = derive_file(Path("scripts/run_rq5_api_mini_single.py"), runner_path)
    agentless_hashes = derive_agentless_files(
        Path("scripts/run_rq5_api_agentless_single.py"),
        Path("scripts/run_agentless_single.py"),
        runner_dir,
    )
    agentless_runner = runner_dir / "run_rq5_api_main_agentless_single.py"
    agentless_core = runner_dir / "run_rq5_api_main_agentless_core.py"
    contract_path = run_dir / "execution_contract.json"
    contract["source_hashes"] = {
        "tranche": _sha256(args.tranche),
        "protocol": _sha256(args.protocol),
        "base_execution_contract": _sha256(args.base_execution_contract),
        "derived_mini_runner": runner_hash,
        "derived_agentless_runner": agentless_hashes["outer"],
        "derived_agentless_core": agentless_hashes["core"],
    }
    if cell["agent"] == "mini_swe_agent":
        command = build_mini_command(
            runner_path,
            cell,
            contract_path,
            args.output_root,
            args.key_file,
            args.ledger,
            repo_root=Path.cwd(),
            wsl_distro=args.wsl_distro,
        )
    else:
        command = build_agentless_command(
            agentless_runner,
            agentless_core,
            cell,
            contract_path,
            args.output_root,
            args.key_file,
            args.ledger,
            repo_root=Path.cwd(),
            wsl_distro=args.wsl_distro,
        )
    if args.preflight_only:
        selected_runner_hash = (
            runner_hash if cell["agent"] == "mini_swe_agent" else agentless_hashes["outer"]
        )
        print(
            json.dumps(
                {
                    "status": "PREFLIGHT_READY",
                    "run_id": cell["run_id"],
                    "agent": cell["agent"],
                    "derived_runner_sha256": selected_runner_hash,
                    "derived_core_sha256": (
                        agentless_hashes["core"] if cell["agent"] == "agentless" else None
                    ),
                    "billable_calls": 0,
                }
            )
        )
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(command, check=False)
    raise SystemExit(governed_return_code(completed.returncode, run_dir / "run_record.json"))


if __name__ == "__main__":
    main()
