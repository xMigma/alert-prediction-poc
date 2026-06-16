from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    input_path: Path = Path("data/clients/Cliente_A/processed/latest.txt")
    split_ratio: float = 0.8
    max_rows: int | None = None
    max_rows_per_group: int | None = None
    group_column: str | None = None
    split_group_column: str | None = None
    train_filter: str = "current_ok_only"
    evaluation_filter: str = "current_ok_only"


@dataclass(frozen=True)
class ModelConfig:
    name: str = "hist_gradient_boosting"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchConfig:
    enabled: bool = False
    metric: str = "f1"
    cv_splits: int = 3
    param_grid: dict[str, list[Any]] = field(default_factory=dict)
    threshold_grid: list[float] = field(default_factory=list)
    min_precision: float = 0.25


@dataclass(frozen=True)
class TrackingConfig:
    enabled: bool = False
    tracking_uri: str = "sqlite:///outputs/tfg/mlflow.db"
    experiment_name: str = "alertas_tfg"
    log_model: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str = "baseline_histgb"
    output_root: Path = Path("outputs")
    run_name: str | None = None
    threshold: float = 0.5
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)


@dataclass(frozen=True)
class ExperimentSummary:
    experiment_name: str
    run_name: str
    model_name: str
    rows_total: int
    rows_train: int
    rows_train_model: int
    rows_test: int
    feature_count: int
    run_dir: Path
    metrics: dict[str, Any]
    search_enabled: bool = False
    best_params: dict[str, Any] = field(default_factory=dict)
    best_cv_metric: float | None = None
    best_threshold: float | None = None


def config_from_yaml(path: Path) -> ExperimentConfig:
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"La config debe ser un mapping YAML: {path}")
    return config_from_mapping(payload)


def config_from_mapping(payload: dict[str, Any]) -> ExperimentConfig:
    data_payload = dict(payload.get("data") or {})
    model_payload = dict(payload.get("model") or {})
    search_payload = dict(payload.get("search") or {})
    tracking_payload = dict(payload.get("tracking") or {})
    return ExperimentConfig(
        experiment_name=payload.get("experiment_name", "baseline_histgb"),
        output_root=Path(payload.get("output_root", "outputs")),
        run_name=payload.get("run_name"),
        threshold=float(payload.get("threshold", 0.5)),
        data=DataConfig(
            input_path=Path(
                data_payload.get(
                    "input_path",
                    "data/clients/Cliente_A/processed/latest.txt",
                )
            ),
            split_ratio=float(data_payload.get("split_ratio", 0.8)),
            max_rows=data_payload.get("max_rows"),
            max_rows_per_group=data_payload.get("max_rows_per_group"),
            group_column=data_payload.get("group_column"),
            split_group_column=data_payload.get("split_group_column"),
            train_filter=data_payload.get("train_filter", "current_ok_only"),
            evaluation_filter=data_payload.get("evaluation_filter", "current_ok_only"),
        ),
        model=ModelConfig(
            name=model_payload.get("name", "hist_gradient_boosting"),
            params=dict(model_payload.get("params") or {}),
        ),
        search=SearchConfig(
            enabled=bool(search_payload.get("enabled", False)),
            metric=search_payload.get("metric", "f1"),
            cv_splits=int(search_payload.get("cv_splits", 3)),
            param_grid=dict(search_payload.get("param_grid") or {}),
            threshold_grid=[float(value) for value in search_payload.get("threshold_grid", [])],
            min_precision=float(search_payload.get("min_precision", 0.25)),
        ),
        tracking=TrackingConfig(
            enabled=bool(tracking_payload.get("enabled", False)),
            tracking_uri=str(tracking_payload.get("tracking_uri", "sqlite:///outputs/tfg/mlflow.db")),
            experiment_name=tracking_payload.get("experiment_name", "alertas_tfg"),
            log_model=bool(tracking_payload.get("log_model", True)),
        ),
    )


def config_to_dict(config: ExperimentConfig, *, run_name: str | None = None) -> dict[str, Any]:
    payload = asdict(config)
    payload["output_root"] = str(config.output_root)
    payload["run_name"] = run_name if run_name is not None else config.run_name
    payload["data"]["input_path"] = str(config.data.input_path)
    payload["tracking"]["tracking_uri"] = str(config.tracking.tracking_uri)
    return payload
