from __future__ import annotations

from pathlib import Path
import json
from typing import Any

from alertas_tfg.config import ExperimentConfig, config_to_dict


def ensure_tracking_store_parent(tracking_uri: str) -> None:
    if not tracking_uri.startswith("sqlite:///"):
        return
    db_path = Path(tracking_uri.removeprefix("sqlite:///"))
    db_path.parent.mkdir(parents=True, exist_ok=True)


def tracking_tags(
    *,
    config: ExperimentConfig,
    run_name: str,
    run_dir: Path,
    client: str,
    model_params: dict[str, Any],
    params_hash_value: str,
    params_summary: str,
) -> dict[str, str]:
    tags = {
        "client": client,
        "model_name": config.model.name,
        "experiment_name": config.experiment_name,
        "run_name": run_name,
        "dataset_path": str(config.data.input_path),
        "train_filter": config.data.train_filter,
        "evaluation_filter": config.data.evaluation_filter,
        "max_rows": str(config.data.max_rows),
        "split_ratio": str(config.data.split_ratio),
        "threshold": str(config.threshold),
        "search_enabled": str(config.search.enabled),
        "selection_metric": config.search.metric if config.search.enabled else "",
        "params_hash": params_hash_value,
        "params_summary": params_summary,
        "local_run_dir": str(run_dir),
    }
    if model_params:
        tags["model_params_keys"] = ",".join(sorted(model_params))
    return tags


def log_mlflow_run(
    *,
    config: ExperimentConfig,
    run_name: str,
    run_dir: Path,
    client: str,
    model_params: dict[str, Any],
    params_hash_value: str,
    params_summary: str,
    metrics: dict[str, Any],
    manifest: dict[str, Any],
    model_path: Path,
    artifact_paths: list[Path],
    sk_model: Any,
    train_features: Any,
    train_target: Any,
    dataset_source: str,
) -> None:
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError as exc:
        raise RuntimeError(
            "MLflow no esta instalado. Ejecuta `.venv/bin/pip install -e .` "
            "y vuelve a lanzar el experimento."
        ) from exc

    mlflow.set_tracking_uri(str(config.tracking.tracking_uri))
    mlflow.set_experiment(config.tracking.experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(
            tracking_tags(
                config=config,
                run_name=run_name,
                run_dir=run_dir,
                client=client,
                model_params=model_params,
                params_hash_value=params_hash_value,
                params_summary=params_summary,
            )
        )
        mlflow.log_params(flatten_params(config_to_dict(config, run_name=run_name)))
        mlflow.log_metrics(numeric_metrics(metrics))
        log_training_dataset(
            mlflow_module=mlflow,
            train_features=train_features,
            train_target=train_target,
            dataset_source=dataset_source,
            run_name=run_name,
        )
        for artifact_path in artifact_paths:
            mlflow.log_artifact(str(artifact_path))
        if config.tracking.log_model:
            mlflow.log_artifact(str(model_path), artifact_path="model")
            mlflow.sklearn.log_model(
                sk_model=sk_model,
                name="model",
                input_example=build_input_example(train_features),
            )
        mlflow.log_dict(manifest, "manifest_inline.json")


def log_training_dataset(
    *,
    mlflow_module: Any,
    train_features: Any,
    train_target: Any,
    dataset_source: str,
    run_name: str,
) -> None:
    dataset_frame = train_features.copy()
    dataset_frame["target_future_30m"] = train_target
    dataset = mlflow_module.data.from_pandas(
        dataset_frame,
        source=dataset_source,
        targets="target_future_30m",
        name=f"{run_name}-training",
    )
    mlflow_module.log_input(dataset, context="training")


def build_input_example(train_features: Any) -> Any:
    example = train_features.head(5).copy()
    for column in example.select_dtypes(include=["category"]).columns:
        example[column] = example[column].astype(str)
    return example


def flatten_params(payload: dict[str, Any], prefix: str = "") -> dict[str, str | int | float | bool | None]:
    params: dict[str, str | int | float | bool | None] = {}
    for key, value in payload.items():
        param_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            params.update(flatten_params(value, prefix=param_key))
        elif isinstance(value, list):
            params[param_key] = json.dumps(value, default=str)
        else:
            params[param_key] = value if value is None or isinstance(value, (str, int, float, bool)) else str(value)
    return params


def numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
