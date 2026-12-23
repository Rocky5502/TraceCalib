from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from tracecalib.pilot.conditions import CONDITIONS

AGENTS = ("mini_swe_agent", "agentless")
LOCAL_MODELS = ("qwen3_8b", "mistral_7b_instruct_v03")
INSTANCE_ID = re.compile(r"^[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class PilotCell:
    run_id: str
    instance_id: str
    agent_id: str
    model_key: str
    condition: str
    seed: int

    def as_dict(self) -> dict[str, str | int]:
        return asdict(self)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def build_matrix(
    task_ids: Iterable[str],
    *,
    agents: Iterable[str] = AGENTS,
    model_keys: Iterable[str] = LOCAL_MODELS,
    conditions: Iterable[str] = CONDITIONS,
    seed: int = 20260825,
) -> list[PilotCell]:
    tasks = list(task_ids)
    agent_values = list(agents)
    model_values = list(model_keys)
    condition_values = list(conditions)
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("Pilot task ids must be nonempty and unique")
    if any(not INSTANCE_ID.fullmatch(task_id) for task_id in tasks):
        raise ValueError("Pilot task ids contain an unsafe instance id")
    if not set(agent_values).issubset(AGENTS) or len(agent_values) != len(set(agent_values)):
        raise ValueError("Pilot agents must be unique supported agents")
    if not set(model_values).issubset(LOCAL_MODELS) or len(model_values) != len(set(model_values)):
        raise ValueError("Pilot models must be unique supported local models")
    if not set(condition_values).issubset(CONDITIONS) or len(condition_values) != len(
        set(condition_values)
    ):
        raise ValueError("Pilot conditions must be unique supported conditions")

    cells = [
        PilotCell(
            run_id="pilot-"
            + "-".join(
                (
                    _slug(model_key),
                    _slug(agent_id),
                    _slug(condition),
                    _slug(instance_id),
                )
            ),
            instance_id=instance_id,
            agent_id=agent_id,
            model_key=model_key,
            condition=condition,
            seed=seed,
        )
        for model_key in model_values
        for condition in condition_values
        for agent_id in agent_values
        for instance_id in tasks
    ]
    if len({cell.run_id for cell in cells}) != len(cells):
        raise ValueError("Pilot run ids are not unique")
    return cells


def cell_state(cell: PilotCell, output_root: Path) -> str:
    run_dir = output_root / cell.run_id
    if (run_dir / "evaluation" / "summary.json").is_file():
        return "evaluated"
    if (run_dir / "run_record.json").is_file() and (run_dir / "prediction.json").is_file():
        return "awaiting_evaluation"
    if run_dir.exists():
        return "partial"
    return "pending"
