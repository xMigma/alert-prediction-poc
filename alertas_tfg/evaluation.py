from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from alertas_tfg.features import TARGET_COLUMN, apply_row_filter, select_feature_frame


def predict_probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        return model.predict(X).astype(float)
    classes = list(model.classes_)
    probabilities = model.predict_proba(X)
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    return probabilities[:, classes.index(1)]


def evaluate_model(
    *,
    model: Any,
    test_df: pd.DataFrame,
    feature_columns: list[str],
    threshold: float,
    evaluation_filter: str = "current_ok_only",
) -> dict[str, Any]:
    eval_df = apply_row_filter(test_df, evaluation_filter)
    if eval_df.empty:
        return {"threshold": threshold, "evaluation_filter": evaluation_filter, "rows_eval": 0}

    y_true = eval_df[TARGET_COLUMN].astype("int8")
    X_test = select_feature_frame(eval_df, feature_columns)
    probabilities = predict_probabilities(model, X_test)
    return evaluate_scores(
        y_true=y_true,
        probabilities=probabilities,
        threshold=threshold,
        evaluation_filter=evaluation_filter,
    )


def evaluate_scores(
    *,
    y_true: pd.Series,
    probabilities: np.ndarray | pd.Series,
    threshold: float,
    evaluation_filter: str | None = None,
) -> dict[str, Any]:
    """Calcula metricas binarias desde probabilidades ya generadas."""
    y_true = pd.Series(y_true).astype("int8")
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(np.int8)
    labels = [0, 1]
    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "rows_eval": int(len(y_true)),
        "positive_rate_real": float(y_true.mean()) if len(y_true) else 0.0,
        "positive_rate_pred": float(predictions.mean()) if len(predictions) else 0.0,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).astype(int).tolist(),
        "labels": labels,
    }
    if evaluation_filter is not None:
        metrics["evaluation_filter"] = evaluation_filter
    if y_true.nunique() == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        metrics["average_precision"] = float(average_precision_score(y_true, probabilities))
    return metrics


def build_predictions_frame(
    *,
    model: Any,
    test_df: pd.DataFrame,
    feature_columns: list[str],
    threshold: float,
) -> pd.DataFrame:
    out = test_df.copy()
    X_test = select_feature_frame(out, feature_columns)
    probabilities = predict_probabilities(model, X_test)
    out["p_alerta"] = probabilities
    out["y_pred"] = (probabilities >= threshold).astype(np.int8)
    out["alerta_real_30m"] = out[TARGET_COLUMN].astype("int8")
    out["pred_30m"] = out["y_pred"].astype("int8")
    if "is_alerta_actual" in out.columns:
        out["es_alerta"] = out["is_alerta_actual"].astype("int8")
    out["prob_alerta_30m"] = out["p_alerta"]
    return out



def evaluate_predictions_frame(
    predictions: pd.DataFrame,
    *,
    threshold: float,
    evaluation_filter: str = "current_ok_only",
) -> dict[str, Any]:
    eval_df = apply_row_filter(predictions, evaluation_filter)
    if eval_df.empty:
        return {"threshold": float(threshold), "evaluation_filter": evaluation_filter, "rows_eval": 0}
    return evaluate_scores(
        y_true=eval_df[TARGET_COLUMN],
        probabilities=eval_df["p_alerta"],
        threshold=threshold,
        evaluation_filter=evaluation_filter,
    )


def evaluate_predictions_by_group(
    predictions: pd.DataFrame,
    *,
    threshold: float,
    group_column: str = "Client",
    evaluation_filter: str = "current_ok_only",
) -> pd.DataFrame:
    if group_column not in predictions.columns:
        return pd.DataFrame()

    records = []
    eval_df = apply_row_filter(predictions, evaluation_filter)
    for group_value, group in eval_df.groupby(group_column, observed=False):
        if group.empty:
            continue
        metrics = evaluate_scores(
            y_true=group[TARGET_COLUMN],
            probabilities=group["p_alerta"],
            threshold=threshold,
            evaluation_filter=evaluation_filter,
        )
        scalar_metrics = {key: value for key, value in metrics.items() if _is_scalar_metric(value)}
        records.append({group_column: group_value, **scalar_metrics})
    return pd.DataFrame(records)


def sweep_prediction_thresholds(
    predictions: pd.DataFrame,
    *,
    thresholds: list[float],
    evaluation_filter: str = "current_ok_only",
) -> pd.DataFrame:
    records = []
    for threshold in thresholds:
        metrics = evaluate_predictions_frame(
            predictions,
            threshold=threshold,
            evaluation_filter=evaluation_filter,
        )
        records.append({key: value for key, value in metrics.items() if _is_scalar_metric(value)})
    return pd.DataFrame(records)


def _is_scalar_metric(value: Any) -> bool:
    return isinstance(value, (int, float, str, bool)) or value is None
