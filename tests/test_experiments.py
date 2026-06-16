from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from alertas_tfg.config import DataConfig, ExperimentConfig, ModelConfig, SearchConfig, TrackingConfig, config_from_mapping
from alertas_tfg.experiments import run_experiment
from alertas_tfg.runs import (
    build_run_name,
    compare_runs,
    infer_client_from_input_path,
    params_hash,
    short_params_summary,
)
from alertas_tfg.features import split_temporally
from alertas_tfg.tracking import flatten_params, numeric_metrics, tracking_tags


def test_split_temporally_keeps_time_order() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=10, freq="5min"),
            "target_future_30m": [0, 1] * 5,
        }
    )

    split = split_temporally(df.sample(frac=1, random_state=1), 0.7)

    assert split.train_df["timestamp"].max() < split.test_df["timestamp"].min()
    assert len(split.train_df) == 7
    assert len(split.test_df) == 3


def test_run_experiment_writes_artifacts(tmp_path: Path) -> None:
    input_path = tmp_path / "dataset.csv"
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=60, freq="5min"),
            "Host": ["h1", "h2"] * 30,
            "Service": ["Ping", "Memory", "CPU"] * 20,
            "is_alerta_actual": [0] * 60,
            "time_sin": [0.1, 0.2, 0.3, 0.4] * 15,
            "time_cos": [0.4, 0.3, 0.2, 0.1] * 15,
            "alerts_last_1H": [0, 1, 0, 2] * 15,
            "ratio_last_1H": [0.0, 0.2, 0.0, 0.4] * 15,
            "target_future_30m": [0, 1, 0, 0, 1, 0] * 10,
        }
    )
    df.to_csv(input_path, index=False)

    summary = run_experiment(
        ExperimentConfig(
            experiment_name="test_run",
            output_root=tmp_path / "outputs",
            run_name="fixed-run",
            threshold=0.5,
            data=DataConfig(
                input_path=input_path,
                split_ratio=0.8,
                train_filter="all",
                evaluation_filter="all",
            ),
            model=ModelConfig(
                name="historical_host_service",
                params={"host_column": "Host", "service_column": "Service", "smoothing": 10.0},
            ),
        )
    )

    assert summary.run_name == "fixed-run"
    assert (summary.run_dir / "model.joblib").exists()
    assert (summary.run_dir / "metrics.json").exists()
    assert (summary.run_dir / "confusion_matrix.csv").exists()
    assert (summary.run_dir / "confusion_matrix.json").exists()
    assert (summary.run_dir / "confusion_matrix.png").exists()
    assert (summary.run_dir / "predictions.csv").exists()
    assert not compare_runs(tmp_path / "outputs" / "runs").empty


def test_config_from_mapping_loads_tracking_section() -> None:
    config = config_from_mapping(
        {
            "tracking": {
                "enabled": True,
                "tracking_uri": "sqlite:///outputs/tfg/mlflow.db",
                "experiment_name": "alertas_tfg",
                "log_model": False,
            }
        }
    )

    assert config.tracking.enabled is True
    assert config.tracking.tracking_uri == "sqlite:///outputs/tfg/mlflow.db"
    assert config.tracking.experiment_name == "alertas_tfg"
    assert config.tracking.log_model is False


def test_config_from_mapping_uses_disabled_search_by_default() -> None:
    config = config_from_mapping({})

    assert config.search.enabled is False
    assert config.search.metric == "f1"
    assert config.search.cv_splits == 3
    assert config.search.param_grid == {}
    assert config.search.threshold_grid == []
    assert config.search.min_precision == 0.25


def test_config_from_mapping_loads_search_section() -> None:
    config = config_from_mapping(
        {
            "search": {
                "enabled": True,
                "metric": "recall",
                "cv_splits": 4,
                "param_grid": {"max_depth": [4, 8]},
                "threshold_grid": [0.4, 0.7],
                "min_precision": 0.3,
            }
        }
    )

    assert config.search.enabled is True
    assert config.search.metric == "recall"
    assert config.search.cv_splits == 4
    assert config.search.param_grid == {"max_depth": [4, 8]}
    assert config.search.threshold_grid == [0.4, 0.7]
    assert config.search.min_precision == 0.3


def test_tracking_helpers_flatten_params_and_keep_numeric_metrics() -> None:
    params = flatten_params({"model": {"name": "dummy", "params": {"depth": 2}}})
    metrics = numeric_metrics({"f1": 0.5, "rows": 10, "labels": [0, 1], "ok": True})

    assert params["model.name"] == "dummy"
    assert params["model.params.depth"] == 2
    assert metrics == {"f1": 0.5, "rows": 10.0}


def test_infer_client_from_input_path_reads_client_folder() -> None:
    path = Path("data/clients/Cliente_A/processed/latest.txt")

    assert infer_client_from_input_path(path) == "Cliente_A"
    assert infer_client_from_input_path(Path("dataset.csv")) == "unknown"


def test_build_run_name_uses_client_model_and_timestamp() -> None:
    now = pd.Timestamp("2026-05-07T10:15:30Z").to_pydatetime()

    assert build_run_name("Cliente_A", "random_forest", now=now) == "Cliente_A-random_forest-20260507T101530Z"


def test_params_hash_is_stable_and_changes_with_params() -> None:
    first = params_hash({"max_depth": 12, "n_estimators": 150})
    same = params_hash({"n_estimators": 150, "max_depth": 12})
    different = params_hash({"max_depth": 8, "n_estimators": 150})

    assert first == same
    assert first != different


def test_tracking_tags_include_identification_fields() -> None:
    config = ExperimentConfig(
        experiment_name="random_forest",
        data=DataConfig(input_path=Path("data/clients/Cliente_A/processed/latest.txt")),
        model=ModelConfig(name="random_forest", params={"max_depth": 12}),
    )
    model_params = {"max_depth": 12}
    hash_value = params_hash(model_params)
    summary = short_params_summary(model_params)

    tags = tracking_tags(
        config=config,
        run_name="Cliente_A-random_forest-20260507T101530Z",
        run_dir=Path("outputs/runs/Cliente_A-random_forest-20260507T101530Z"),
        client="Cliente_A",
        model_params=model_params,
        params_hash_value=hash_value,
        params_summary=summary,
    )

    assert tags["client"] == "Cliente_A"
    assert tags["model_name"] == "random_forest"
    assert tags["params_hash"] == hash_value
    assert tags["params_summary"] == "max_depth=12"
    assert tags["train_filter"] == "current_ok_only"


def test_run_experiment_with_grid_search_writes_best_model_and_results(tmp_path: Path) -> None:
    input_path = tmp_path / "dataset.csv"
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=80, freq="5min"),
            "Host": ["h1", "h2"] * 40,
            "Service": ["Ping", "Memory", "CPU", "Disk"] * 20,
            "is_alerta_actual": [0] * 80,
            "time_sin": [0.1, 0.2, 0.3, 0.4] * 20,
            "time_cos": [0.4, 0.3, 0.2, 0.1] * 20,
            "target_future_30m": [0, 1, 0, 0, 1, 0, 0, 1] * 10,
        }
    )
    df.to_csv(input_path, index=False)

    summary = run_experiment(
        ExperimentConfig(
            experiment_name="grid_run",
            output_root=tmp_path / "outputs",
            run_name="grid-run",
            threshold=0.5,
            data=DataConfig(input_path=input_path, split_ratio=0.8, train_filter="all", evaluation_filter="all"),
            model=ModelConfig(
                name="historical_host_service",
                params={"host_column": "Host", "service_column": "Service", "smoothing": 10.0},
            ),
            search=SearchConfig(
                enabled=True,
                metric="f1",
                cv_splits=2,
                param_grid={"smoothing": [1.0, 5.0]},
                threshold_grid=[0.25, 0.5],
            ),
        )
    )

    manifest = (summary.run_dir / "manifest.json").read_text(encoding="utf-8")
    assert summary.search_enabled is True
    assert summary.best_params["smoothing"] in {1.0, 5.0}
    assert summary.best_threshold in {0.25, 0.5}
    assert (summary.run_dir / "model.joblib").exists()
    assert (summary.run_dir / "predictions.csv").exists()
    assert (summary.run_dir / "grid_search_results.csv").exists()
    assert (summary.run_dir / "grid_search_results.json").exists()
    assert '"search_enabled": true' in manifest
    assert '"client": "unknown"' in manifest
    assert '"params_hash"' in manifest
    assert '"params_summary"' in manifest
    assert '"best_params"' in manifest
    assert '"best_cv_metric"' in manifest
    assert '"best_threshold"' in manifest
    assert not compare_runs(tmp_path / "outputs" / "runs").empty


def test_run_experiment_auto_name_uses_client_and_model(tmp_path: Path) -> None:
    data_root = tmp_path / "data" / "clients" / "Cliente_A" / "processed"
    data_root.mkdir(parents=True)
    input_path = data_root / "dataset.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=40, freq="5min"),
            "Host": ["h1"] * 40,
            "Service": ["Ping"] * 40,
            "is_alerta_actual": [0] * 40,
            "time_sin": [0.1, 0.2] * 20,
            "time_cos": [0.2, 0.1] * 20,
            "target_future_30m": [0, 1] * 20,
        }
    ).to_csv(input_path, index=False)

    summary = run_experiment(
        ExperimentConfig(
            experiment_name="auto_name",
            output_root=tmp_path / "outputs",
            data=DataConfig(input_path=input_path, split_ratio=0.8, train_filter="all", evaluation_filter="all"),
            model=ModelConfig(
                name="historical_host_service",
                params={"host_column": "Host", "service_column": "Service", "smoothing": 10.0},
            ),
        )
    )

    assert summary.run_name.startswith("Cliente_A-historical_host_service-")


def test_compare_runs_keeps_old_manifest_compatibility(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "old-run"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        """{
  "run_name": "old-run",
  "experiment_name": "old",
  "model_name": "historical_host_service",
  "rows_total": 10,
  "rows_train_model": 8,
  "rows_test": 2,
  "feature_count": 3,
  "metrics": {"f1": 0.5, "recall": 0.25}
}
""",
        encoding="utf-8",
    )

    summary = compare_runs(tmp_path / "runs")

    assert summary.loc[0, "run_name"] == "old-run"
    assert "client" in summary.columns
    assert pd.isna(summary.loc[0, "client"])


def test_run_experiment_writes_artifacts_before_missing_mlflow_error(tmp_path: Path) -> None:
    input_path = tmp_path / "dataset.csv"
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=20, freq="5min"),
            "Host": ["h1"] * 20,
            "Service": ["Ping"] * 20,
            "is_alerta_actual": [0] * 20,
            "time_sin": [0.1, 0.2] * 10,
            "time_cos": [0.2, 0.1] * 10,
            "target_future_30m": [0, 1] * 10,
        }
    )
    df.to_csv(input_path, index=False)

    config = ExperimentConfig(
        experiment_name="missing_mlflow",
        output_root=tmp_path / "outputs",
        run_name="missing-mlflow-run",
        data=DataConfig(input_path=input_path, split_ratio=0.8, train_filter="all", evaluation_filter="all"),
        model=ModelConfig(
            name="historical_host_service",
            params={"host_column": "Host", "service_column": "Service", "smoothing": 10.0},
        ),
        tracking=TrackingConfig(enabled=True, tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
    )

    try:
        run_experiment(config)
    except RuntimeError as exc:
        assert "MLflow no esta instalado" in str(exc)
    else:
        assert (tmp_path / "mlflow.db").exists()

    run_dir = tmp_path / "outputs" / "runs" / "missing-mlflow-run"
    assert (run_dir / "model.joblib").exists()
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "confusion_matrix.csv").exists()
    assert (run_dir / "confusion_matrix.json").exists()
    assert (run_dir / "confusion_matrix.png").exists()


def test_run_experiment_writes_metrics_by_client_for_unified_dataset(tmp_path: Path) -> None:
    input_path = tmp_path / "dataset.csv"
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=60, freq="5min"),
            "Client": ["Cliente_A", "Cliente_B", "Cliente_C"] * 20,
            "Host": ["h1", "h2", "h3"] * 20,
            "Service": ["Ping", "Memory", "CPU"] * 20,
            "is_alerta_actual": [0] * 60,
            "time_sin": [0.1, 0.2, 0.3, 0.4] * 15,
            "time_cos": [0.4, 0.3, 0.2, 0.1] * 15,
            "target_future_30m": [0, 1, 0, 0, 1, 0] * 10,
        }
    )
    df.to_csv(input_path, index=False)

    summary = run_experiment(
        ExperimentConfig(
            experiment_name="unified_smoke",
            output_root=tmp_path / "outputs",
            run_name="unified-smoke",
            threshold=0.5,
            data=DataConfig(input_path=input_path, split_ratio=0.8, train_filter="all", evaluation_filter="all"),
            model=ModelConfig(
                name="historical_host_service",
                params={"host_column": "Host", "service_column": "Service", "smoothing": 10.0},
            ),
        )
    )

    manifest = (summary.run_dir / "manifest.json").read_text(encoding="utf-8")
    assert (summary.run_dir / "metrics_by_client.csv").exists()
    assert (summary.run_dir / "metrics_by_client.json").exists()
    assert '"metrics_by_client_csv_path"' in manifest


def test_tfg_code_does_not_import_main_package() -> None:
    for path in Path(".").rglob("*.py"):
        if ".ipynb_checkpoints" in path.parts or ".venv" in path.parts or "outputs" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert all(not name.startswith("alertas" + "_predictivas") for name in names), path


def test_run_experiment_accepts_parquet_input(tmp_path: Path) -> None:
    input_path = tmp_path / "dataset.parquet"
    pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=40, freq="5min"),
        "Host": ["h1", "h2"] * 20, "Service": ["Ping", "CPU"] * 20,
        "is_alerta_actual": [0] * 40, "time_sin": [0.1, 0.2] * 20, "target_future_30m": [0, 1] * 20,
    }).to_parquet(input_path, index=False)

    summary = run_experiment(ExperimentConfig(experiment_name="parquet", output_root=tmp_path / "outputs", run_name="parquet-run", data=DataConfig(input_path=input_path, split_ratio=0.8, train_filter="all", evaluation_filter="all"), model=ModelConfig(name="historical_host_service", params={"host_column": "Host", "service_column": "Service", "smoothing": 10.0})))

    assert summary.run_name == "parquet-run"
    assert (summary.run_dir / "manifest.json").exists()
