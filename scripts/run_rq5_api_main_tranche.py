"""Run or dry-plan one frozen RQ5 API MAIN tranche through a cell handler.

The orchestrator is manifest-scoped, sequential, resumable, and duplicate-safe.  It
does not implement provider calls itself; an explicitly supplied handler must emit
one terminal run directory per cell.  Without ``--execute`` it performs no calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracecalib.instrumentation.schema import RunRecord, RunStatus

CONTINUATION_STATUSES = {
    RunStatus.COMPLETED_VALID_SUCCESS,
    RunStatus.COMPLETED_VALID_AGENT_FAILURE,
    RunStatus.PROTOCOL_EXCLUSION,
    RunStatus.DUPLICATE_OR_LEAKAGE_EXCLUSION,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def validate_launch_inputs(
    tranche: dict[str, Any],
    protocol: dict[str, Any],
    authorization: dict[str, Any],
    *,
    tranche_sha256: str,
    protocol_sha256: str,
) -> list[dict[str, Any]]:
    if tranche.get("status") != "FROZEN_READY_NOT_LAUNCHED":
        raise ValueError("RQ5 API tranche is not frozen-ready")
    if tranche.get("cell_count") != 24 or len(tranche.get("cells") or []) != 24:
        raise ValueError("RQ5 API tranche must contain exactly 24 cells")
    if tranche.get("protocol_sha256") != protocol_sha256:
        raise ValueError("tranche does not bind the supplied RQ5 API protocol")
    if protocol.get("total_cells") != 912 or len(protocol.get("cells") or []) != 912:
        raise ValueError("canonical RQ5 API protocol does not contain 912 cells")
    if authorization.get("protocol_sha256") != protocol_sha256:
        raise ValueError("execution authorization does not bind the supplied protocol")
    if authorization.get("authorized_cells") != 912:
        raise ValueError("execution authorization does not cover the frozen matrix")
    if authorization.get("execution_policy") != (
        "staged bounded tranches with acceptance audit before scaling"
    ):
        raise ValueError("bounded staged execution authorization is absent")

    canonical = {str(cell["run_id"]): cell for cell in protocol["cells"]}
    cells = list(tranche["cells"])
    if len({str(cell["run_id"]) for cell in cells}) != len(cells):
        raise ValueError("duplicate run IDs in RQ5 API tranche")
    for cell in cells:
        run_id = str(cell["run_id"])
        if run_id not in canonical or canonical[run_id] != cell:
            raise ValueError(f"tranche cell differs from canonical protocol: {run_id}")
    return cells


def classify_cells(cells: list[dict[str, Any]], output_root: Path) -> dict[str, list[str]]:
    pending: list[str] = []
    terminal: list[str] = []
    partial: list[str] = []
    for cell in cells:
        run_id = str(cell["run_id"])
        run_dir = output_root / run_id
        record = run_dir / "run_record.json"
        if record.is_file():
            terminal.append(run_id)
        elif run_dir.exists() and any(run_dir.iterdir()):
            partial.append(run_id)
        else:
            pending.append(run_id)
    return {"pending": pending, "terminal": terminal, "partial": partial}


def allows_continuation(cell: dict[str, Any], output_root: Path) -> bool:
    """A terminal record can also represent a stopped tranche."""
    try:
        record = RunRecord.model_validate_json(
            (output_root / cell["run_id"] / "run_record.json").read_bytes()
        )
    except (OSError, ValueError):
        return False
    return (
        record.status in CONTINUATION_STATUSES
        and record.run_id == cell["run_id"]
        and record.task_id == cell["instance_id"]
        and record.agent_id == cell["agent"]
        and record.model_id == cell["model_id"]
        and record.condition == cell["condition"]
    )


def build_handler_command(
    handler: Path,
    cell: dict[str, Any],
    *,
    tranche_path: Path,
    protocol_path: Path,
    output_root: Path,
) -> list[str]:
    return [
        sys.executable,
        str(handler),
        "--run-id",
        str(cell["run_id"]),
        "--tranche",
        str(tranche_path),
        "--protocol",
        str(protocol_path),
        "--output-root",
        str(output_root),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tranche", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--plan-out", type=Path, required=True)
    parser.add_argument("--handler", type=Path)
    parser.add_argument("--handler-capabilities", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    tranche = _load(args.tranche)
    protocol = _load(args.protocol)
    authorization = _load(args.authorization)
    tranche_sha256 = _sha256(args.tranche)
    protocol_sha256 = _sha256(args.protocol)
    cells = validate_launch_inputs(
        tranche,
        protocol,
        authorization,
        tranche_sha256=tranche_sha256,
        protocol_sha256=protocol_sha256,
    )
    census = classify_cells(cells, args.output_root)
    cells_by_id = {cell["run_id"]: cell for cell in cells}
    stopped = [
        run_id for run_id in census["terminal"]
        if not allows_continuation(cells_by_id[run_id], args.output_root)
    ]
    if census["partial"]:
        raise ValueError("partial run directories require governance before launch")
    if args.execute and stopped:
        raise SystemExit("STOP_AND_PRESERVE: prior terminal records require governed recovery")
    if args.execute and args.handler is None:
        raise ValueError("--handler is required with --execute")
    if args.handler is not None and not args.handler.is_file():
        raise ValueError("RQ5 API MAIN cell handler does not exist")
    capabilities = _load(args.handler_capabilities) if args.handler_capabilities else {}
    required_agents = {str(cell["agent"]) for cell in cells}
    handler_all_agents_ready = bool(args.handler) and all(
        capabilities.get(agent) == "READY" for agent in required_agents
    )
    if args.execute and not handler_all_agents_ready:
        raise ValueError("RQ5 API MAIN handler is not READY for every frozen agent")

    commands = [
        build_handler_command(
            args.handler,
            cells_by_id[run_id],
            tranche_path=args.tranche,
            protocol_path=args.protocol,
            output_root=args.output_root,
        )
        for run_id in census["pending"]
    ] if args.handler and not stopped else []
    dry_status = "DRY_RUN_READY" if handler_all_agents_ready else "DRY_RUN_BLOCKED_HANDLER"
    if stopped:
        dry_status = "DRY_RUN_STOP_AND_PRESERVE"
    plan = {
        "schema_version": "rq5-api-main-launch-plan-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": dry_status if not args.execute else "EXECUTION_STARTED",
        "tranche_id": tranche["tranche_id"],
        "tranche_sha256": tranche_sha256,
        "protocol_sha256": protocol_sha256,
        "cell_count": len(cells),
        "terminal_before_launch": len(census["terminal"]),
        "stop_records_before_launch": len(stopped),
        "pending_before_launch": len(census["pending"]),
        "partial_before_launch": len(census["partial"]),
        "execute_requested": args.execute,
        "handler_bound": args.handler is not None,
        "handler_all_agents_ready": handler_all_agents_ready,
        "handler_capabilities": capabilities,
        "billable_calls_during_planning": 0,
        "commands": commands,
    }
    args.plan_out.parent.mkdir(parents=True, exist_ok=True)
    args.plan_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if not args.execute:
        summary_fields = (
            "status", "cell_count", "pending_before_launch", "stop_records_before_launch"
        )
        print(json.dumps({key: plan[key] for key in summary_fields}))
        return

    assert args.handler is not None
    for run_id, command in zip(census["pending"], commands, strict=True):
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)
        if not allows_continuation(cells_by_id[run_id], args.output_root):
            raise SystemExit("STOP_AND_PRESERVE: handler did not leave an acceptable disposition")
    print(json.dumps({"status": "EXECUTION_COMMANDS_COMPLETED", "commands": len(commands)}))


if __name__ == "__main__":
    main()
