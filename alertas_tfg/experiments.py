from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from joblib import dump

from alertas_tfg.artifacts import (
    write_confusion_matrix_artifacts,
    write_json,
    write_yaml,
)
from alertas_tfg.config import (
    ExperimentConfig,
    ExperimentSummary,
    config_to_dict,
)
from alertas_tfg.evaluation import build_predictions_frame, evaluate_model, evaluate_predictions_by_group
from alertas_tfg.features import (
    build_training_matrix,
    load_dataset,
    resolve_dataset_path,
    split_temporally,
    take_temporal_sample,
)
from alertas_tfg.models import build_model
from alertas_tfg.runs import (
    build_run_name,
    infer_client_from_input_path,
    params_hash,
    short_params_summary,
)
from alertas_tfg.search import run_temporal_grid_search
from alertas_tfg.tracking import (
    ensure_tracking_store_parent,
    log_mlflow_run,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _RunContext:
    client: str
    run_name: str
    run_dir: Path


@dataclass(frozen=True)
class _SearchOutcome:
    result: dict[str, Any] | None
    best_params: dict[str, Any]
    effective_threshold: float
    model_params: dict[str, Any]
    params_hash_value: str
    params_summary: str


@dataclass(frozen=True)
class _RunArtifacts:
    model_path: Path
    predictions_path: Path
    metrics_path: Path
    confusion_matrix_csv_path: Path
    confusion_matrix_json_path: Path
    confusion_matrix_png_path: Path
    metrics_by_client_csv_path: Path
    metrics_by_client_json_path: Path
    config_path: Path
    manifest_path: Path
    grid_search_csv_path: Path
    grid_search_json_path: Path
    manifest: dict[str, Any]


def run_experiment(config: ExperimentConfig) -> ExperimentSummary:
    context = _prepare_run_context(config)
    df, split = _load_and_split_dataset(config)
    search = _resolve_search(config, split.train_df)
    model, matrix = _train_final_model(config, split.train_df, search.model_params)
    metrics, predictions = _evaluate_final_model(config, split.test_df, matrix, model, search.effective_threshold)
    artifacts = _write_run_artifacts(config, context, df, split, search, matrix, model, metrics, predictions)
    _log_tracking(config, context, search, metrics, artifacts, matrix, model)
    return _build_summary(config, context, split, search, matrix, metrics)


def _prepare_run_context(config: ExperimentConfig) -> _RunContext:
    client = infer_client_from_input_path(config.data.input_path)
    run_name = config.run_name or build_run_name(client, config.model.name)
    run_dir = config.output_root / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Iniciando experimento run=%s experiment=%s model=%s",
        run_name,
        config.experiment_name,
        config.model.name,
    )
    logger.info("Artefactos del run en %s", run_dir)
    return _RunContext(client=client, run_name=run_name, run_dir=run_dir)


def _load_and_split_dataset(config: ExperimentConfig) -> tuple[Any, Any]:
    logger.info("Cargando dataset desde %s", config.data.input_path)
    df = load_dataset(config.data.input_path, max_rows=config.data.max_rows)
    logger.info("Dataset cargado shape=%s", df.shape)
    df = take_temporal_sample(df, config.data.max_rows)
    logger.info("Dataset tras muestreo temporal max_rows=%s shape=%s", config.data.max_rows, df.shape)
    split = split_temporally(df, config.data.split_ratio)
    logger.info(
        "Split temporal completado split_ratio=%s rows_train=%s rows_test=%s",
        config.data.split_ratio,
        len(split.train_df),
        len(split.test_df),
    )
    return df, split


def _resolve_search(config: ExperimentConfig, train_df: Any) -> _SearchOutcome:
    search_result = run_temporal_grid_search(config, train_df) if config.search.enabled else None
    best_params = search_result["best_params"] if search_result is not None else {}
    effective_threshold = search_result["best_threshold"] if search_result is not None else config.threshold
    model_params = {**config.model.params, **best_params}
    run_params_hash = params_hash(model_params)
    run_params_summary = short_params_summary(model_params)
    if search_result is not None:
        logger.info(
            "Grid search finalizado selection_metric=%s best_cv_metric=%s best_threshold=%s best_params=%s",
            config.search.metric,
            search_result["best_cv_metric"],
            effective_threshold,
            best_params,
        )
    return _SearchOutcome(
        result=search_result,
        best_params=best_params,
        effective_threshold=effective_threshold,
        model_params=model_params,
        params_hash_value=run_params_hash,
        params_summary=run_params_summary,
    )


def _train_final_model(config: ExperimentConfig, train_df: Any, model_params: dict[str, Any]) -> tuple[Any, Any]:
    matrix = build_training_matrix(train_df, train_filter=config.data.train_filter)
    logger.info(
        "Matriz de entrenamiento preparada rows=%s features=%s train_filter=%s",
        matrix.rows_after_filter,
        len(matrix.feature_columns),
        config.data.train_filter,
    )
    model = build_model(config.model.name, model_params)
    logger.info("Entrenando modelo final %s con params=%s", config.model.name, model_params)
    model.fit(matrix.X, matrix.y)
    logger.info("Modelo final entrenado")
    return model, matrix


def _evaluate_final_model(
    config: ExperimentConfig,
    test_df: Any,
    matrix: Any,
    model: Any,
    effective_threshold: float,
) -> tuple[dict[str, Any], Any]:
    logger.info("Evaluando modelo en test final evaluation_filter=%s", config.data.evaluation_filter)
    metrics = evaluate_model(
        model=model,
        test_df=test_df,
        feature_columns=matrix.feature_columns,
        threshold=effective_threshold,
        evaluation_filter=config.data.evaluation_filter,
    )
    logger.info(
        "Evaluacion completada rows_eval=%s f1=%s precision=%s recall=%s roc_auc=%s",
        metrics.get("rows_eval"),
        metrics.get("f1"),
        metrics.get("precision"),
        metrics.get("recall"),
        metrics.get("roc_auc"),
    )
    logger.info("Generando predicciones para test final")
    predictions = build_predictions_frame(
        model=model,
        test_df=test_df,
        feature_columns=matrix.feature_columns,
        threshold=effective_threshold,
    )
    return metrics, predictions


def _write_run_artifacts(
    config: ExperimentConfig,
    context: _RunContext,
    df: Any,
    split: Any,
    search: _SearchOutcome,
    matrix: Any,
    model: Any,
    metrics: dict[str, Any],
    predictions: Any,
) -> _RunArtifacts:
    resolved_config = config_to_dict(config, run_name=context.run_name)
    resolved_config["threshold"] = search.effective_threshold
    artifact = {
        "model": model,
        "feature_columns": matrix.feature_columns,
        "target_column": "target_future_30m",
        "threshold": search.effective_threshold,
        "config": resolved_config,
    }
    model_path = context.run_dir / "model.joblib"
    predictions_path = context.run_dir / "predictions.csv"
    metrics_path = context.run_dir / "metrics.json"
    confusion_matrix_csv_path = context.run_dir / "confusion_matrix.csv"
    confusion_matrix_json_path = context.run_dir / "confusion_matrix.json"
    confusion_matrix_png_path = context.run_dir / "confusion_matrix.png"
    metrics_by_client_csv_path = context.run_dir / "metrics_by_client.csv"
    metrics_by_client_json_path = context.run_dir / "metrics_by_client.json"
    config_path = context.run_dir / "config_resolved.yml"
    manifest_path = context.run_dir / "manifest.json"
    grid_search_csv_path = context.run_dir / "grid_search_results.csv"
    grid_search_json_path = context.run_dir / "grid_search_results.json"

    logger.info("Guardando artefactos locales del run")
    dump(artifact, model_path)
    predictions.to_csv(predictions_path, index=False)
    write_json(metrics_path, metrics)
    write_confusion_matrix_artifacts(
        confusion_matrix_csv_path,
        confusion_matrix_json_path,
        confusion_matrix_png_path,
        metrics,
    )
    metrics_by_client = evaluate_predictions_by_group(
        predictions,
        threshold=search.effective_threshold,
        group_column="Client",
        evaluation_filter=config.data.evaluation_filter,
    )
    if not metrics_by_client.empty:
        metrics_by_client.to_csv(metrics_by_client_csv_path, index=False)
        write_json(
            metrics_by_client_json_path,
            {"group_column": "Client", "records": metrics_by_client.to_dict(orient="records")},
        )
    write_yaml(config_path, resolved_config)
    if search.result is not None:
        search.result["results"].to_csv(grid_search_csv_path, index=False)
        write_json(
            grid_search_json_path,
            {
                "selection_metric": config.search.metric,
                "min_precision": config.search.min_precision,
                "best_params": search.best_params,
                "best_cv_metric": search.result["best_cv_metric"],
                "best_threshold": search.effective_threshold,
                "results": search.result["records"],
            },
        )

    manifest = {
        "experiment_name": config.experiment_name,
        "run_name": context.run_name,
        "client": context.client,
        "dataset_path": str(config.data.input_path),
        "model_name": config.model.name,
        "model_params": search.model_params,
        "params_hash": search.params_hash_value,
        "params_summary": search.params_summary,
        "train_filter": config.data.train_filter,
        "evaluation_filter": config.data.evaluation_filter,
        "max_rows": config.data.max_rows,
        "split_ratio": config.data.split_ratio,
        "rows_total": int(len(df)),
        "rows_train": int(len(split.train_df)),
        "rows_train_model": int(matrix.rows_after_filter),
        "rows_test": int(len(split.test_df)),
        "feature_count": int(len(matrix.feature_columns)),
        "search_enabled": config.search.enabled,
        "selection_metric": config.search.metric if config.search.enabled else None,
        "min_precision": config.search.min_precision if config.search.enabled else None,
        "threshold": search.effective_threshold,
        "configured_threshold": config.threshold,
        "best_threshold": search.effective_threshold if search.result is not None else None,
        "best_params": search.best_params,
        "best_cv_metric": search.result["best_cv_metric"] if search.result is not None else None,
        "grid_search_results_path": str(grid_search_csv_path) if search.result is not None else None,
        "confusion_matrix_csv_path": str(confusion_matrix_csv_path) if confusion_matrix_csv_path.exists() else None,
        "confusion_matrix_json_path": str(confusion_matrix_json_path) if confusion_matrix_json_path.exists() else None,
        "confusion_matrix_png_path": str(confusion_matrix_png_path) if confusion_matrix_png_path.exists() else None,
        "metrics_by_client_csv_path": str(metrics_by_client_csv_path) if metrics_by_client_csv_path.exists() else None,
        "metrics_by_client_json_path": str(metrics_by_client_json_path) if metrics_by_client_json_path.exists() else None,
        "metrics": metrics,
    }
    write_json(manifest_path, manifest)
    logger.info("Artefactos locales guardados en %s", context.run_dir)
    return _RunArtifacts(
        model_path=model_path,
        predictions_path=predictions_path,
        metrics_path=metrics_path,
        confusion_matrix_csv_path=confusion_matrix_csv_path,
        confusion_matrix_json_path=confusion_matrix_json_path,
        confusion_matrix_png_path=confusion_matrix_png_path,
        metrics_by_client_csv_path=metrics_by_client_csv_path,
        metrics_by_client_json_path=metrics_by_client_json_path,
        config_path=config_path,
        manifest_path=manifest_path,
        grid_search_csv_path=grid_search_csv_path,
        grid_search_json_path=grid_search_json_path,
        manifest=manifest,
    )


def _log_tracking(
    config: ExperimentConfig,
    context: _RunContext,
    search: _SearchOutcome,
    metrics: dict[str, Any],
    artifacts: _RunArtifacts,
    matrix: Any,
    model: Any,
) -> None:
    if config.tracking.enabled:
        logger.info("Registrando run en MLflow tracking_uri=%s", config.tracking.tracking_uri)
        ensure_tracking_store_parent(config.tracking.tracking_uri)
        artifact_paths = [artifacts.metrics_path, artifacts.manifest_path, artifacts.config_path, artifacts.predictions_path]
        if artifacts.confusion_matrix_csv_path.exists():
            artifact_paths.append(artifacts.confusion_matrix_csv_path)
        if artifacts.confusion_matrix_json_path.exists():
            artifact_paths.append(artifacts.confusion_matrix_json_path)
        if artifacts.confusion_matrix_png_path.exists():
            artifact_paths.append(artifacts.confusion_matrix_png_path)
        if artifacts.metrics_by_client_csv_path.exists():
            artifact_paths.append(artifacts.metrics_by_client_csv_path)
        if artifacts.metrics_by_client_json_path.exists():
            artifact_paths.append(artifacts.metrics_by_client_json_path)
        if search.result is not None:
            artifact_paths.extend([artifacts.grid_search_csv_path, artifacts.grid_search_json_path])
        log_mlflow_run(
            config=config,
            run_name=context.run_name,
            run_dir=context.run_dir,
            client=context.client,
            model_params=search.model_params,
            params_hash_value=search.params_hash_value,
            params_summary=search.params_summary,
            metrics=metrics,
            manifest=artifacts.manifest,
            model_path=artifacts.model_path,
            artifact_paths=artifact_paths,
            sk_model=model,
            train_features=matrix.X,
            train_target=matrix.y,
            dataset_source=resolve_dataset_path(config.data.input_path).resolve().as_uri(),
        )
        logger.info("Run registrado en MLflow")
    else:
        logger.info("Tracking MLflow desactivado para este run")


def _build_summary(
    config: ExperimentConfig,
    context: _RunContext,
    split: Any,
    search: _SearchOutcome,
    matrix: Any,
    metrics: dict[str, Any],
) -> ExperimentSummary:
    return ExperimentSummary(
        experiment_name=config.experiment_name,
        run_name=context.run_name,
        model_name=config.model.name,
        rows_total=len(split.train_df) + len(split.test_df),
        rows_train=len(split.train_df),
        rows_train_model=matrix.rows_after_filter,
        rows_test=len(split.test_df),
        feature_count=len(matrix.feature_columns),
        run_dir=context.run_dir,
        metrics=metrics,
        search_enabled=config.search.enabled,
        best_params=search.best_params,
        best_cv_metric=search.result["best_cv_metric"] if search.result is not None else None,
        best_threshold=search.effective_threshold if search.result is not None else None,
    )
