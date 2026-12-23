from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from tracecalib.instrumentation.schema import Stage

STAGE_LABELS = tuple(stage.value for stage in Stage)
PROBABILITY_COLUMNS = tuple(f"prob_{stage}" for stage in STAGE_LABELS)
REQUIRED_COLUMNS = {
    "run_id",
    "repository",
    "checkpoint",
    "method",
    "domain",
    "true_stage",
    *PROBABILITY_COLUMNS,
}


@dataclass(frozen=True)
class StageAttributionEvaluation:
    """RQ2 aggregate and per-stage evaluation tables."""

    summary: pd.DataFrame
    per_stage: pd.DataFrame


def _validate_predictions(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required RQ2 prediction columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("RQ2 prediction input is empty")
    if frame[list(REQUIRED_COLUMNS)].isna().any(axis=None):
        raise ValueError("RQ2 prediction fields cannot contain missing values")

    invalid_labels = set(frame["true_stage"].astype(str)).difference(STAGE_LABELS)
    if invalid_labels:
        raise ValueError(f"unknown true_stage values: {sorted(invalid_labels)}")

    probabilities = frame[list(PROBABILITY_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError("stage probabilities must be finite")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("stage probabilities must lie in [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("stage probabilities must sum to 1 for every row")

    if not np.isfinite(frame["checkpoint"].to_numpy(dtype=float)).all():
        raise ValueError("checkpoint values must be finite")
    duplicate_key = ["run_id", "checkpoint", "method"]
    if frame.duplicated(duplicate_key).any():
        raise ValueError(f"duplicate RQ2 prediction key: {duplicate_key}")


def _expected_calibration_error(
    outcomes: np.ndarray, probabilities: np.ndarray, *, bins: int
) -> float:
    if bins < 1:
        raise ValueError("bins must be positive")
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_ids = np.minimum(np.digitize(probabilities, edges[1:-1], right=True), bins - 1)
    error = 0.0
    for index in range(bins):
        mask = bin_ids == index
        if not np.any(mask):
            continue
        error += float(mask.mean()) * abs(
            float(probabilities[mask].mean()) - float(outcomes[mask].mean())
        )
    return float(error)


def _evaluate_group(
    group: pd.DataFrame, *, method: str, domain: str, bins: int
) -> tuple[dict[str, object], list[dict[str, object]]]:
    probabilities = group[list(PROBABILITY_COLUMNS)].to_numpy(dtype=float)
    truth = group["true_stage"].astype(str).to_numpy()
    ranking = np.argsort(-probabilities, axis=1, kind="stable")
    predicted = np.asarray(STAGE_LABELS, dtype=object)[ranking[:, 0]]
    top_two = np.asarray(STAGE_LABELS, dtype=object)[ranking[:, :2]]
    confidence = probabilities[np.arange(len(group)), ranking[:, 0]]
    correct = predicted == truth

    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        predicted,
        labels=list(STAGE_LABELS),
        zero_division=0,
    )
    per_stage: list[dict[str, object]] = []
    for index, stage in enumerate(STAGE_LABELS):
        binary_truth = (truth == stage).astype(int)
        per_stage.append(
            {
                "method": method,
                "domain": domain,
                "stage": stage,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "one_vs_rest_ece": _expected_calibration_error(
                    binary_truth, probabilities[:, index], bins=bins
                ),
            }
        )

    summary: dict[str, object] = {
        "method": method,
        "domain": domain,
        "valid_n": len(group),
        "macro_f1": float(
            f1_score(
                truth,
                predicted,
                labels=list(STAGE_LABELS),
                average="macro",
                zero_division=0,
            )
        ),
        "top1": float(correct.mean()),
        "top2": float(np.any(top_two == truth[:, None], axis=1).mean()),
        "stage_ece": _expected_calibration_error(correct.astype(int), confidence, bins=bins),
    }
    return summary, per_stage


def evaluate_stage_attribution(
    frame: pd.DataFrame, *, bins: int = 10
) -> StageAttributionEvaluation:
    """Evaluate already-produced RQ2 stage probabilities by method and domain.

    This function performs no fitting or threshold selection. The caller is responsible for
    supplying prediction rows produced under the frozen train/calibration/test protocol. Macro-F1
    uses the complete frozen :class:`Stage` enum, including zero-support stages. ``stage_ece`` is
    top-label multiclass ECE; the per-stage table additionally reports one-vs-rest ECE.
    """
    if bins < 1:
        raise ValueError("bins must be positive")
    _validate_predictions(frame)

    summaries: list[dict[str, object]] = []
    per_stage_rows: list[dict[str, object]] = []
    for (method, domain), group in frame.groupby(["method", "domain"], sort=True):
        summary, stage_rows = _evaluate_group(
            group,
            method=str(method),
            domain=str(domain),
            bins=bins,
        )
        summaries.append(summary)
        per_stage_rows.extend(stage_rows)
    return StageAttributionEvaluation(
        summary=pd.DataFrame(summaries),
        per_stage=pd.DataFrame(per_stage_rows),
    )
