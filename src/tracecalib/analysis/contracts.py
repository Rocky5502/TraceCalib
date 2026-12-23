from __future__ import annotations

from typing import Literal

import pandas as pd

PIPELINE_VALIDATION_STATUS = "PIPELINE_VALIDATION_ONLY"
CHECKPOINTS = (0.25, 0.5, 0.75, 1.0)
OUTCOME_FIELDS = frozenset({"status", "resolved", "y_true", "risk_score", "true_stage"})
WHITE_BOX_FIELDS = frozenset(
    {
        "uncertainty_mean_mean_token_entropy",
        "uncertainty_mean_mean_token_logprob",
    }
)
LOMO_METADATA_FIELDS = frozenset(
    {
        "run_id",
        "task_id",
        "model_id",
        "model_revision",
        "model_family",
        "agent_id",
        "condition",
        "seed",
        "checkpoint",
        "access_regime",
        "repository",
        "partition",
    }
)


def validate_online_features(frame: pd.DataFrame) -> None:
    """Reject outcome leakage, duplicate prefixes, and incomplete checkpoint grids."""
    required = {"run_id", "checkpoint", "model_id", "agent_id"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"missing online feature columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("online feature table is empty")
    if leaked := OUTCOME_FIELDS.intersection(frame.columns):
        raise ValueError(f"offline outcomes leaked into online features: {sorted(leaked)}")
    if frame.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("duplicate run/checkpoint online feature rows")
    observed = set(frame["checkpoint"].astype(float))
    if observed != set(CHECKPOINTS):
        raise ValueError(
            f"checkpoint grid must be {list(CHECKPOINTS)}; observed {sorted(observed)}"
        )
    counts = frame.groupby("run_id", sort=False)["checkpoint"].nunique()
    if not counts.eq(len(CHECKPOINTS)).all():
        raise ValueError("every run must have exactly four checkpoint rows")


def validate_lomo_rows(
    frame: pd.DataFrame,
    *,
    target_family: str,
    role: Literal["fit", "calibration"],
) -> None:
    """Enforce the no-target-family and no-sealed-test LOMO fitting boundary."""
    required = {"run_id", "model_family", "partition"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"missing LOMO guard columns: {sorted(missing)}")
    if frame.empty:
        return
    partitions = set(frame["partition"].astype(str))
    expected_partition = "train" if role == "fit" else "calibration"
    if partitions != {expected_partition}:
        raise ValueError(
            f"{role} rows must come only from {expected_partition}; observed {sorted(partitions)}"
        )
    families = set(frame["model_family"].astype(str))
    if target_family in families:
        raise ValueError(f"target family {target_family!r} cannot enter {role} rows")


def build_lomo_fold_contract(
    outcomes: pd.DataFrame, *, target_family: str
) -> dict[str, object]:
    """Build an executable TRAIN/CALIBRATION-only fold contract without test outcomes."""
    required = {"run_id", "model_family", "partition"}
    if missing := required.difference(outcomes.columns):
        raise ValueError(f"missing LOMO outcome columns: {sorted(missing)}")
    if "test" in set(outcomes["partition"].astype(str)):
        raise ValueError("Sealed-test outcomes cannot enter a LOMO preparation contract")

    non_target = outcomes[outcomes["model_family"].astype(str) != target_family]
    fit = non_target[non_target["partition"].astype(str) == "train"]
    calibration = non_target[non_target["partition"].astype(str) == "calibration"]
    validate_lomo_rows(fit, target_family=target_family, role="fit")
    validate_lomo_rows(calibration, target_family=target_family, role="calibration")
    fit_ids = sorted(set(fit["run_id"].astype(str)))
    calibration_ids = sorted(set(calibration["run_id"].astype(str)))
    overlap = sorted(set(fit_ids).intersection(calibration_ids))
    if overlap:
        raise ValueError(f"fit/calibration run overlap: {overlap}")
    return {
        "target_family": target_family,
        "fit_run_ids": fit_ids,
        "calibration_run_ids": calibration_ids,
        "sealed_test_run_ids": [],
        "target_family_absent_from_fit": True,
        "target_family_absent_from_calibration": True,
        "sealed_test_outcomes_loaded": False,
        "fit_calibration_overlap": [],
        "fit_ready": bool(fit_ids),
        "calibration_ready": bool(calibration_ids),
        "evaluation_ready": False,
        "status": PIPELINE_VALIDATION_STATUS,
    }
