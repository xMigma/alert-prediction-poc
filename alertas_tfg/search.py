from __future__ import annotations

from itertools import product
import json
import logging
from typing import Any

import pandas as pd

from alertas_tfg.config import ExperimentConfig, SearchConfig
from alertas_tfg.evaluation import evaluate_model
from alertas_tfg.features import build_training_matrix
from alertas_tfg.models import build_model


logger = logging.getLogger(__name__)


def run_temporal_grid_search(config: ExperimentConfig, train_df: pd.DataFrame) -> dict[str, Any]:
    param_combinations = expand_param_grid(config.search.param_grid)
    folds = temporal_cv_folds(train_df, config.search.cv_splits)
    thresholds = threshold_candidates(config)
    records: list[dict[str, Any]] = []
    total_fits = len(param_combinations) * len(folds)
    logger.info(
        "Iniciando grid search temporal combinaciones=%s thresholds=%s cv_splits=%s total_fits=%s metric=%s min_precision=%s",
        len(param_combinations),
        len(thresholds),
        len(folds),
        total_fits,
        config.search.metric,
        config.search.min_precision,
    )

    for combo_index, params in enumerate(param_combinations):
        records.extend(
            _evaluate_param_combination(
                config=config,
                params=params,
                combo_index=combo_index,
                total_combinations=len(param_combinations),
                folds=folds,
                thresholds=thresholds,
            )
        )

    results = pd.DataFrame(records)
    best_row = _select_best_search_row(results, config.search)
    best_params = json.loads(best_row["params"])
    best_cv_metric = float(best_row["_selection_metric"])
    best_threshold = float(best_row["threshold"])
    logger.info(
        "Mejor combinacion grid search best_%s=%s threshold=%s params=%s",
        config.search.metric,
        best_cv_metric,
        best_threshold,
        best_params,
    )
    results = results.drop(columns=["_selection_metric"], errors="ignore")
    return _build_search_result(
        best_params=best_params,
        best_cv_metric=best_cv_metric,
        best_threshold=best_threshold,
        results=results,
        records=records,
    )


def _evaluate_param_combination(
    *,
    config: ExperimentConfig,
    params: dict[str, Any],
    combo_index: int,
    total_combinations: int,
    folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    metrics_by_threshold: dict[float, list[dict[str, Any]]] = {threshold: [] for threshold in thresholds}
    model_params = {**config.model.params, **params}
    logger.info("Grid search combinacion %s/%s params=%s", combo_index + 1, total_combinations, params)

    for fold_index, (fold_train_df, fold_val_df) in enumerate(folds):
        fold_records = _evaluate_fold(
            config=config,
            params=params,
            model_params=model_params,
            combo_index=combo_index,
            total_combinations=total_combinations,
            fold_index=fold_index,
            total_folds=len(folds),
            fold_train_df=fold_train_df,
            fold_val_df=fold_val_df,
            thresholds=thresholds,
        )
        records.extend(fold_records)
        for record in fold_records:
            threshold = float(record["threshold"])
            metrics_by_threshold[threshold].append(_metrics_from_fold_record(record))

    records.extend(
        _build_mean_records(
            params=params,
            combo_index=combo_index,
            total_combinations=total_combinations,
            metrics_by_threshold=metrics_by_threshold,
            selection_metric=config.search.metric,
        )
    )
    return records


def _evaluate_fold(
    *,
    config: ExperimentConfig,
    params: dict[str, Any],
    model_params: dict[str, Any],
    combo_index: int,
    total_combinations: int,
    fold_index: int,
    total_folds: int,
    fold_train_df: pd.DataFrame,
    fold_val_df: pd.DataFrame,
    thresholds: list[float],
) -> list[dict[str, Any]]:
    logger.info(
        "Entrenando fold %s/%s de combinacion %s/%s rows_train=%s rows_val=%s",
        fold_index + 1,
        total_folds,
        combo_index + 1,
        total_combinations,
        len(fold_train_df),
        len(fold_val_df),
    )
    matrix = build_training_matrix(fold_train_df, train_filter=config.data.train_filter)
    model = build_model(config.model.name, model_params)
    model.fit(matrix.X, matrix.y)

    records: list[dict[str, Any]] = []
    for threshold in thresholds:
        metrics = evaluate_model(
            model=model,
            test_df=fold_val_df,
            feature_columns=matrix.feature_columns,
            threshold=threshold,
            evaluation_filter=config.data.evaluation_filter,
        )
        metrics["selection_score"] = selection_metric_value(metrics, config.search)
        logger.info(
            "Fold evaluado combo=%s/%s fold=%s/%s threshold=%s selection_metric=%s selection_score=%s f1=%s precision=%s recall=%s",
            combo_index + 1,
            total_combinations,
            fold_index + 1,
            total_folds,
            threshold,
            config.search.metric,
            metrics.get("selection_score"),
            metrics.get("f1"),
            metrics.get("precision"),
            metrics.get("recall"),
        )
        records.append(_build_fold_record(params, combo_index, fold_index, threshold, metrics))
    return records


def _build_fold_record(
    params: dict[str, Any],
    combo_index: int,
    fold_index: int,
    threshold: float,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "combo_index": combo_index,
        "fold": fold_index,
        "threshold": threshold,
        "params": json.dumps(params, sort_keys=True, default=str),
        **{f"param_{key}": value for key, value in params.items()},
        **{f"fold_{key}": value for key, value in metrics.items() if is_scalar_metric(value)},
    }


def _metrics_from_fold_record(record: dict[str, Any]) -> dict[str, Any]:
    prefix = "fold_"
    return {key.removeprefix(prefix): value for key, value in record.items() if key.startswith(prefix)}


def _build_mean_records(
    *,
    params: dict[str, Any],
    combo_index: int,
    total_combinations: int,
    metrics_by_threshold: dict[float, list[dict[str, Any]]],
    selection_metric: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for threshold, fold_metrics in metrics_by_threshold.items():
        mean_metrics = mean_numeric_metrics(fold_metrics)
        logger.info(
            "Combinacion %s/%s completada threshold=%s selection_metric=%s mean_selection_score=%s mean_precision=%s mean_recall=%s mean_f1=%s",
            combo_index + 1,
            total_combinations,
            threshold,
            selection_metric,
            mean_metrics.get("selection_score"),
            mean_metrics.get("precision"),
            mean_metrics.get("recall"),
            mean_metrics.get("f1"),
        )
        records.append(
            {
                "combo_index": combo_index,
                "fold": "mean",
                "threshold": threshold,
                "params": json.dumps(params, sort_keys=True, default=str),
                **{f"param_{key}": value for key, value in params.items()},
                **{f"mean_{key}": value for key, value in mean_metrics.items()},
            }
        )
    return records


def _select_best_search_row(results: pd.DataFrame, search: SearchConfig) -> pd.Series:
    mean_rows = results[results["fold"].eq("mean")].copy()
    metric_column = "mean_selection_score"
    if metric_column not in mean_rows.columns:
        raise ValueError(f"La metrica de seleccion no esta disponible en el grid search: {search.metric}")
    mean_rows["_selection_metric"] = pd.to_numeric(mean_rows[metric_column], errors="coerce").fillna(float("-inf"))
    tie_breakers = [column for column in ("mean_precision", "mean_recall", "mean_f1") if column in mean_rows.columns]
    return mean_rows.sort_values(["_selection_metric", *tie_breakers], ascending=False).iloc[0]


def _build_search_result(
    *,
    best_params: dict[str, Any],
    best_cv_metric: float,
    best_threshold: float,
    results: pd.DataFrame,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "best_params": best_params,
        "best_cv_metric": best_cv_metric,
        "best_threshold": best_threshold,
        "results": results,
        "records": records,
    }


def threshold_candidates(config: ExperimentConfig) -> list[float]:
    thresholds = config.search.threshold_grid or [config.threshold]
    if not thresholds:
        raise ValueError("search.threshold_grid no puede estar vacio")
    out = [float(threshold) for threshold in thresholds]
    if any(threshold < 0 or threshold > 1 for threshold in out):
        raise ValueError("Los thresholds deben estar entre 0 y 1")
    return sorted(set(out))


def selection_metric_value(metrics: dict[str, Any], search: SearchConfig) -> float:
    if search.metric in {"f1_at_min_precision", "recall_at_min_precision"}:
        precision = metrics.get("precision")
        target_metric = "f1" if search.metric == "f1_at_min_precision" else "recall"
        target_value = metrics.get(target_metric)
        if not is_numeric_metric(precision) or not is_numeric_metric(target_value):
            return float("-inf")
        if float(precision) >= search.min_precision:
            return float(target_value)
        return float(precision) - search.min_precision

    value = metrics.get(search.metric)
    return float(value) if is_numeric_metric(value) else float("-inf")


def expand_param_grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not param_grid:
        raise ValueError("search.param_grid no puede estar vacio cuando search.enabled=true")
    keys = list(param_grid)
    values = [param_grid[key] for key in keys]
    if any(not isinstance(options, list) or not options for options in values):
        raise ValueError("Cada entrada de search.param_grid debe ser una lista no vacia")
    return [dict(zip(keys, combination)) for combination in product(*values)]


def temporal_cv_folds(train_df: pd.DataFrame, cv_splits: int) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    if cv_splits < 2:
        raise ValueError("search.cv_splits debe ser >= 2")
    ordered = train_df.sort_values("timestamp").reset_index(drop=True) if "timestamp" in train_df.columns else train_df
    if len(ordered) < cv_splits + 1:
        raise ValueError("No hay filas suficientes para construir folds temporales")
    fold_size = len(ordered) // (cv_splits + 1)
    if fold_size == 0:
        raise ValueError("No hay filas suficientes para construir folds temporales")

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for fold_index in range(cv_splits):
        train_end = fold_size * (fold_index + 1)
        val_end = fold_size * (fold_index + 2) if fold_index < cv_splits - 1 else len(ordered)
        fold_train_df = ordered.iloc[:train_end].copy()
        fold_val_df = ordered.iloc[train_end:val_end].copy()
        if fold_train_df.empty or fold_val_df.empty:
            raise ValueError("Un fold temporal queda vacio")
        folds.append((fold_train_df, fold_val_df))
    return folds


def mean_numeric_metrics(metrics_by_fold: list[dict[str, Any]]) -> dict[str, float]:
    metric_names = sorted(
        {key for metrics in metrics_by_fold for key, value in metrics.items() if is_numeric_metric(value)}
    )
    means: dict[str, float] = {}
    for metric_name in metric_names:
        values = [
            float(metrics[metric_name])
            for metrics in metrics_by_fold
            if metric_name in metrics and is_numeric_metric(metrics[metric_name])
        ]
        if values:
            means[metric_name] = float(sum(values) / len(values))
    return means


def is_scalar_metric(value: Any) -> bool:
    return isinstance(value, (int, float, str, bool)) or value is None


def is_numeric_metric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
