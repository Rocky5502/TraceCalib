from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SweBenchEvaluation:
    instance_id: str
    resolved: bool
    report_path: str
    raw: dict[str, object]


def build_evaluation_command(
    swebench_root: str | Path,
    *,
    predictions_path: str | Path,
    run_id: str,
    dataset_name: str = "princeton-nlp/SWE-bench_Verified",
    max_workers: int = 1,
) -> list[str]:
    root = Path(swebench_root)
    harness = root / "swebench" / "harness" / "run_evaluation.py"
    if not harness.is_file():
        raise FileNotFoundError(f"SWE-bench harness not found: {harness}")
    return [
        "python",
        str(harness),
        "--dataset_name",
        dataset_name,
        "--predictions_path",
        str(predictions_path),
        "--max_workers",
        str(max_workers),
        "--run_id",
        run_id,
    ]


def parse_report(path: str | Path, instance_id: str) -> SweBenchEvaluation:
    report_path = Path(path)
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    resolved_ids = set(raw.get("resolved_ids", []))
    return SweBenchEvaluation(
        instance_id=instance_id,
        resolved=instance_id in resolved_ids,
        report_path=str(report_path),
        raw=raw,
    )
