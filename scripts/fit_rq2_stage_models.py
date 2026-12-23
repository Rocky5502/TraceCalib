from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


SEED = 20261004
CLASSES = ["retrieval", "planning", "execution", "repair"]
C_GRID = [0.01, 0.1, 1.0, 10.0]
UNCERTAINTY_COLUMNS = [
    "uncertainty_mean_mean_token_entropy",
    "uncertainty_mean_mean_token_logprob",
    "uncertainty_mean_sample_disagreement",
    "uncertainty_mean_self_consistency",
    "uncertainty_mean_verbal_confidence",
]
STAGE_COLUMNS = [
    "stage_fraction_execution",
    "stage_fraction_generation",
    "stage_fraction_other",
    "stage_fraction_planning",
    "stage_fraction_repair",
    "stage_fraction_retrieval",
    "stage_fraction_specification",
]
FULL_COLUMNS = [
    "event_count", "unique_stage_count", "stage_transition_rate", "input_tokens",
    "output_tokens", "output_input_ratio", "model_event_fraction", "tool_event_fraction",
    "tool_error_fraction", "test_event_fraction", "retrieval_reference_count",
    "action_repeat_rate", "prompt_repeat_rate", "response_repeat_rate",
    "observation_repeat_rate", *UNCERTAINTY_COLUMNS, *STAGE_COLUMNS,
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ScalarRiskSpline(BaseEstimator, TransformerMixin):
    """Map five uncertainty measurements to one risk and a seven-term spline basis."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.spline = SplineTransformer(
            n_knots=6, degree=3, include_bias=False, extrapolation="constant"
        )

    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> "ScalarRiskSpline":
        values = self.imputer.fit_transform(x)
        standardized = self.scaler.fit_transform(values)
        risk = self._risk(standardized)
        self.spline.fit(risk)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        values = self.imputer.transform(x)
        standardized = self.scaler.transform(values)
        return self.spline.transform(self._risk(standardized))

    @staticmethod
    def _risk(standardized: np.ndarray) -> np.ndarray:
        # Entropy, negative log probability, and disagreement increase risk;
        # self-consistency and verbal confidence decrease it.
        signs = np.asarray([1.0, -1.0, 1.0, -1.0, -1.0])
        return (standardized * signs).mean(axis=1, keepdims=True)


def wide_final_features(long_features: pd.DataFrame) -> pd.DataFrame:
    final = long_features[long_features["checkpoint"] == 1.0].copy()
    id_columns = [
        "run_id", "partition", "condition", "agent_id", "seed", "model_id",
        "task_id", "model_revision", "repository", "checkpoint",
    ]
    value_columns = [
        column for column in final.columns if column not in id_columns + ["stage", "stage_fraction"]
    ]
    run_features = final[id_columns + value_columns].drop_duplicates(subset=["run_id"])
    if run_features["run_id"].duplicated().any():
        raise ValueError("non-stage final features are not unique per run")
    stage = final.pivot(index="run_id", columns="stage", values="stage_fraction")
    stage.columns = [f"stage_fraction_{value}" for value in stage.columns]
    result = run_features.merge(stage.reset_index(), on="run_id", validate="one_to_one")
    missing = set(FULL_COLUMNS).difference(result.columns)
    if missing:
        raise ValueError(f"missing frozen features: {sorted(missing)}")
    return result


def _classifier(c_value: float) -> LogisticRegression:
    return LogisticRegression(
        C=c_value,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5000,
        random_state=SEED,
    )


def build_model(method: str, c_value: float) -> tuple[Pipeline, list[str]]:
    if method == "full_decomposed_tracecalib":
        features = FULL_COLUMNS
        transform: Any = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=7, random_state=SEED)),
            ]
        )
    elif method == "matched_parameter_scalar_temporal":
        features = UNCERTAINTY_COLUMNS
        transform = ScalarRiskSpline()
    elif method == "non_temporal_uncertainty":
        features = UNCERTAINTY_COLUMNS
        transform = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
    elif method == "stage_without_propagation":
        features = STAGE_COLUMNS
        transform = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
    else:
        raise ValueError(f"unknown method: {method}")
    return Pipeline([("transform", transform), ("classifier", _classifier(c_value))]), features


def select_c(frame: pd.DataFrame, method: str) -> tuple[float, list[dict[str, Any]]]:
    logo = LeaveOneGroupOut()
    rows: list[dict[str, Any]] = []
    _, features = build_model(method, C_GRID[0])
    x = frame[features].to_numpy(float)
    y = frame["final_stage"].astype(str).to_numpy()
    groups = frame["repository_target"].astype(str).to_numpy()
    for c_value in C_GRID:
        fold_scores: list[float] = []
        for train_index, valid_index in logo.split(x, y, groups):
            model, _ = build_model(method, c_value)
            model.fit(x[train_index], y[train_index])
            prediction = model.predict(x[valid_index])
            fold_scores.append(
                float(f1_score(y[valid_index], prediction, labels=CLASSES, average="macro", zero_division=0))
            )
        rows.append(
            {
                "method": method,
                "C": c_value,
                "fold_scores": fold_scores,
                "mean_macro_f1": float(np.mean(fold_scores)),
            }
        )
    best = sorted(rows, key=lambda row: (-row["mean_macro_f1"], row["C"]))[0]
    return float(best["C"]), rows


def temperature_scale(probabilities: np.ndarray, truth: np.ndarray) -> float:
    clipped = np.clip(probabilities, 1e-12, 1.0)
    logits = np.log(clipped)
    indices = np.asarray([CLASSES.index(value) for value in truth], dtype=int)

    def objective(temperature: float) -> float:
        scaled = logits / temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        log_normalizer = np.log(np.exp(scaled).sum(axis=1))
        return float(np.mean(log_normalizer - scaled[np.arange(len(indices)), indices]))

    result = minimize_scalar(objective, bounds=(0.05, 10.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"temperature optimization failed: {result.message}")
    return float(result.x)


def calibrated_probabilities(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=1, keepdims=True)


def _ece(truth: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    prediction = np.asarray(CLASSES, dtype=object)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = prediction == truth
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.minimum(np.digitize(confidence, edges[1:-1], right=True), bins - 1)
    return float(
        sum(
            float((ids == index).mean())
            * abs(float(confidence[ids == index].mean()) - float(correct[ids == index].mean()))
            for index in range(bins)
            if np.any(ids == index)
        )
    )


def metrics(truth: np.ndarray, probabilities: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ranking = np.argsort(-probabilities, axis=1, kind="stable")
    prediction = np.asarray(CLASSES, dtype=object)[ranking[:, 0]]
    top_two = np.asarray(CLASSES, dtype=object)[ranking[:, :2]]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=CLASSES, zero_division=0
    )
    summary = {
        "n": len(truth),
        "macro_f1": float(f1_score(truth, prediction, labels=CLASSES, average="macro", zero_division=0)),
        "top1": float((prediction == truth).mean()),
        "top2": float(np.any(top_two == truth[:, None], axis=1).mean()),
        "stage_ece": _ece(truth, probabilities),
    }
    per_class = [
        {
            "stage": stage,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, stage in enumerate(CLASSES)
    ]
    return summary, per_class


def grouped_bootstrap_macro_f1(
    frame: pd.DataFrame, probabilities: np.ndarray, draws: int = 2000
) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    repositories = sorted(frame["repository_target"].astype(str).unique())
    values: list[float] = []
    truth = frame["final_stage"].astype(str).to_numpy()
    for _ in range(draws):
        sampled = rng.choice(repositories, size=len(repositories), replace=True)
        indices = np.concatenate(
            [np.flatnonzero(frame["repository_target"].astype(str).to_numpy() == repo) for repo in sampled]
        )
        prediction = np.asarray(CLASSES, dtype=object)[probabilities[indices].argmax(axis=1)]
        values.append(
            float(f1_score(truth[indices], prediction, labels=CLASSES, average="macro", zero_division=0))
        )
    return {
        "low": float(np.quantile(values, 0.025)),
        "high": float(np.quantile(values, 0.975)),
        "draws": draws,
    }


def _prediction_rows(
    frame: pd.DataFrame, method: str, partition: str, probabilities: np.ndarray
) -> pd.DataFrame:
    result = frame[["run_id", "task_id", "repository", "condition", "agent_id", "model_id"]].copy()
    result.insert(0, "method", method)
    result.insert(1, "partition", partition)
    for index, stage in enumerate(CLASSES):
        result[f"prob_{stage}"] = probabilities[:, index]
    result["predicted_stage"] = np.asarray(CLASSES, dtype=object)[probabilities.argmax(axis=1)]
    return result


def fit_and_lock(targets_path: Path, feature_path: Path, contract_path: Path, out_dir: Path) -> dict[str, Any]:
    targets = pd.read_parquet(targets_path)
    targets = targets[targets["final_stage"].isin(CLASSES)].copy()
    train = targets[targets["partition_target"] == "train"].reset_index(drop=True)
    calibration = targets[targets["partition_target"] == "calibration"].reset_index(drop=True)
    if len(train) != 48 or len(calibration) != 43:
        raise ValueError("primary sparse-class population changed")
    wide = wide_final_features(pd.read_parquet(feature_path))
    test = wide[wide["partition"] == "test"].sort_values("run_id").reset_index(drop=True)
    if len(test) != 143 or test["run_id"].duplicated().any():
        raise ValueError("expected 143 unique frozen TEST feature rows")

    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "models"
    model_dir.mkdir(exist_ok=True)
    cv_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    cal_predictions: list[pd.DataFrame] = []
    test_predictions: list[pd.DataFrame] = []
    models: dict[str, Any] = {}

    for method in (
        "full_decomposed_tracecalib",
        "matched_parameter_scalar_temporal",
        "non_temporal_uncertainty",
        "stage_without_propagation",
    ):
        best_c, cv = select_c(train, method)
        cv_rows.extend(cv)
        model, features = build_model(method, best_c)
        model.fit(train[features].to_numpy(float), train["final_stage"].astype(str).to_numpy())
        raw_cal = model.predict_proba(calibration[features].to_numpy(float))
        # sklearn sorts classes; restore the frozen class order before calibration.
        order = [list(model.named_steps["classifier"].classes_).index(stage) for stage in CLASSES]
        raw_cal = raw_cal[:, order]
        temperature = temperature_scale(raw_cal, calibration["final_stage"].astype(str).to_numpy())
        cal_probs = calibrated_probabilities(raw_cal, temperature)
        raw_test = model.predict_proba(test[features].to_numpy(float))[:, order]
        test_probs = calibrated_probabilities(raw_test, temperature)
        summary, per_class = metrics(calibration["final_stage"].astype(str).to_numpy(), cal_probs)
        summary.update(
            {
                "method": method,
                "best_C": best_c,
                "temperature": temperature,
                "macro_f1_ci": grouped_bootstrap_macro_f1(calibration, cal_probs),
                "interpretation": "CALIBRATION_PIPELINE_VALIDATION_NOT_FINAL_TEST_RESULT",
            }
        )
        summaries.append(summary)
        for row in per_class:
            per_class_rows.append({"method": method, **row})
        cal_predictions.append(_prediction_rows(calibration, method, "calibration", cal_probs))
        test_predictions.append(_prediction_rows(test, method, "test", test_probs))
        model_path = model_dir / f"{method}.joblib"
        joblib.dump({"model": model, "features": features, "temperature": temperature, "classes": CLASSES}, model_path)
        models[method] = {
            "path": str(model_path),
            "sha256": _sha256(model_path),
            "best_C": best_c,
            "temperature": temperature,
            "features": features,
            "classifier_input_width": int(model.named_steps["transform"].transform(train[features].to_numpy(float)).shape[1]),
        }

    cv_path = out_dir / "train_logo_selection.json"
    cv_path.write_text(json.dumps(cv_rows, indent=2) + "\n", encoding="utf-8")
    summary_path = out_dir / "calibration_metrics.json"
    summary_path.write_text(
        json.dumps({"summary": summaries, "per_class": per_class_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    cal_path = out_dir / "calibration_predictions.parquet"
    pd.concat(cal_predictions, ignore_index=True).to_parquet(cal_path, index=False)
    test_path = out_dir / "test_predictions_locked.parquet"
    pd.concat(test_predictions, ignore_index=True).to_parquet(test_path, index=False)
    payload = {
        "schema_version": 1,
        "lock_id": "rq2-stage-model-lock-v1",
        "locked_at_utc": datetime.now(UTC).isoformat(),
        "status": "MODEL_AND_ALL_TEST_FEATURE_PREDICTIONS_LOCKED_TEST_LABELS_UNSEEN",
        "contract": str(contract_path),
        "contract_sha256": _sha256(contract_path),
        "targets_sha256": _sha256(targets_path),
        "features_sha256": _sha256(feature_path),
        "fit_population": {"train": len(train), "calibration": len(calibration)},
        "test_feature_rows_per_method": len(test),
        "test_labels_read": False,
        "test_outcomes_used_for_fit_selection_or_calibration": False,
        "models": models,
        "artifacts": {
            "train_logo_selection": {"path": str(cv_path), "sha256": _sha256(cv_path)},
            "calibration_metrics": {"path": str(summary_path), "sha256": _sha256(summary_path)},
            "calibration_predictions": {"path": str(cal_path), "sha256": _sha256(cal_path)},
            "test_predictions_locked": {"path": str(test_path), "sha256": _sha256(test_path)},
        },
        "next_gate": "construct neutral TEST failure packets without exposing these predictions to reviewers",
    }
    lock_path = out_dir / "rq2_stage_model_lock.json"
    lock_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and lock the frozen RQ2 stage models")
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = fit_and_lock(args.targets, args.features, args.contract, args.out_dir)
    print(json.dumps({"status": payload["status"], "fit_population": payload["fit_population"], "test_feature_rows_per_method": payload["test_feature_rows_per_method"]}, indent=2))


if __name__ == "__main__":
    main()
