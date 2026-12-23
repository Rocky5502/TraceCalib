from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tracecalib.analysis.contracts import OUTCOME_FIELDS

RQ1Method = Literal["scalar_temporal_model", "tracecalib_se"]

SCALAR_TEMPORAL_FEATURES = (
    "observed_progress",
    "uncertainty_mean_mean_token_entropy",
    "uncertainty_mean_mean_token_logprob",
    "uncertainty_mean_sample_disagreement",
    "uncertainty_mean_self_consistency",
    "uncertainty_mean_verbal_confidence",
)
TRACECALIB_FEATURES = SCALAR_TEMPORAL_FEATURES + (
    "unique_stage_count",
    "stage_transition_rate",
    "stage_fraction_specification",
    "stage_fraction_retrieval",
    "stage_fraction_planning",
    "stage_fraction_generation",
    "stage_fraction_execution",
    "stage_fraction_repair",
    "stage_fraction_other",
    "tool_error_fraction",
    "test_event_fraction",
    "retrieval_reference_count",
    "action_repeat_rate",
    "prompt_repeat_rate",
    "response_repeat_rate",
    "observation_repeat_rate",
)
METHOD_FEATURES = {
    "scalar_temporal_model": SCALAR_TEMPORAL_FEATURES,
    "tracecalib_se": TRACECALIB_FEATURES,
}
ALLOWED_PARTITIONS = frozenset({"train", "calibration"})


def _validate_features(frame: pd.DataFrame, fields: tuple[str, ...]) -> None:
    required = {"run_id", "checkpoint", "partition", *fields}
    if missing := required.difference(frame.columns):
        raise ValueError(f"missing RQ1 feature columns: {sorted(missing)}")
    if leaked := OUTCOME_FIELDS.intersection(frame.columns):
        raise ValueError(f"outcomes leaked into RQ1 feature input: {sorted(leaked)}")
    partitions = set(frame["partition"].astype(str))
    if not partitions.issubset(ALLOWED_PARTITIONS):
        raise ValueError(f"sealed or unknown feature partition supplied: {sorted(partitions)}")
    values = frame[list(fields)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("RQ1 predictors must be finite and complete")
    if frame.duplicated(["run_id", "checkpoint"]).any():
        raise ValueError("duplicate RQ1 run/checkpoint feature rows")


def _validate_outcomes(frame: pd.DataFrame) -> None:
    required = {"run_id", "partition", "resolved"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"missing RQ1 outcome columns: {sorted(missing)}")
    partitions = set(frame["partition"].astype(str))
    if not partitions.issubset(ALLOWED_PARTITIONS):
        raise ValueError(f"sealed or unknown outcome partition supplied: {sorted(partitions)}")
    if frame.duplicated("run_id").any():
        raise ValueError("duplicate RQ1 outcome run IDs")
    values = set(frame["resolved"].astype(int))
    if not values.issubset({0, 1}):
        raise ValueError("resolved outcomes must be binary")


@dataclass(frozen=True)
class RQ1RiskModel:
    method: RQ1Method
    checkpoint: float
    feature_fields: tuple[str, ...]
    estimator: Pipeline
    calibrator: LogisticRegression

    def predict_failure_probability(self, features: pd.DataFrame) -> np.ndarray:
        """Score TRAIN/CALIBRATION features only; sealed TEST is fail-closed."""
        _validate_features(features, self.feature_fields)
        if set(features["checkpoint"].astype(float)) != {self.checkpoint}:
            raise ValueError("prediction rows do not match the fitted checkpoint")
        raw = self.estimator.decision_function(features[list(self.feature_fields)])
        return self.calibrator.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]


def fit_rq1_risk_model(
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    method: RQ1Method,
    checkpoint: float,
    random_seed: int = 20260825,
) -> RQ1RiskModel:
    """Fit on TRAIN and calibrate on CALIBRATION without accessing TEST outcomes."""
    fields = METHOD_FEATURES[method]
    _validate_features(features, fields)
    _validate_outcomes(outcomes)
    checkpoint_rows = features[features["checkpoint"].astype(float) == checkpoint].copy()
    if checkpoint_rows.empty:
        raise ValueError(f"no feature rows for checkpoint {checkpoint}")
    joined = checkpoint_rows.merge(
        outcomes[["run_id", "partition", "resolved"]],
        on=["run_id", "partition"],
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(checkpoint_rows):
        raise ValueError("every RQ1 feature row must have one unsealed outcome")
    train = joined[joined["partition"] == "train"]
    calibration = joined[joined["partition"] == "calibration"]
    if train.empty or calibration.empty:
        raise ValueError("RQ1 fitting requires both TRAIN and CALIBRATION rows")
    y_train = (~train["resolved"].astype(bool)).astype(int)
    y_calibration = (~calibration["resolved"].astype(bool)).astype(int)
    if y_train.nunique() != 2 or y_calibration.nunique() != 2:
        raise ValueError("TRAIN and CALIBRATION must each contain both outcome classes")

    estimator = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "risk",
                LogisticRegression(
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=random_seed,
                ),
            ),
        ]
    )
    estimator.fit(train[list(fields)], y_train)
    calibration_logits = estimator.decision_function(calibration[list(fields)])
    calibrator = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        random_state=random_seed,
    )
    calibrator.fit(np.asarray(calibration_logits).reshape(-1, 1), y_calibration)
    return RQ1RiskModel(
        method=method,
        checkpoint=float(checkpoint),
        feature_fields=fields,
        estimator=estimator,
        calibrator=calibrator,
    )
