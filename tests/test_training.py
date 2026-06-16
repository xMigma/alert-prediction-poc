from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from alertas_tfg.models import available_model_names
from alertas_tfg.config import DataConfig, ExperimentConfig, ModelConfig, TrackingConfig
from alertas_tfg.experiments import run_experiment
from alertas_tfg.train_cli import parse_args

def _write_dataset(path: Path, rows: int = 80, *, include_client: bool = True) -> None:
    records = []
    for index in range(rows):
        records.append(
            {
                "timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=5 * index),
                "Host": f"h{index % 4}",
                "Service": f"s{index % 3}",
                "is_alerta_actual": 0,
                "is_weekend": 0,
                "time_sin": (index % 10) / 10,
                "time_cos": 1 - (index % 10) / 10,
                "target_future_30m": int(index % 5 == 0),
                **({"Client": ["A", "B"][index % 2]} if include_client else {}),
            }
        )
    pd.DataFrame(records).to_csv(path, index=False)


def _write_historical_config(path: Path, *, dataset: Path, output_root: Path, run_name: str) -> None:
    path.write_text(
        f"""experiment_name: cli_config_smoke
output_root: {output_root.as_posix()}
run_name: {run_name}
threshold: 0.5
data:
  input_path: {dataset.as_posix()}
  split_ratio: 0.8
  train_filter: all
  evaluation_filter: all
model:
  name: historical_host_service
  params:
    host_column: Host
    service_column: Service
    smoothing: 10.0
search:
  enabled: false
tracking:
  enabled: false
  tracking_uri: sqlite:///{(output_root / "mlflow.db").as_posix()}
  experiment_name: test
  log_model: false
""",
        encoding="utf-8",
    )


def test_train_cli_accepts_every_model() -> None:
    for model_name in available_model_names():
        args = parse_args(
            [
                "--model", model_name,
                "--input-path", "data.csv",
                "--run-name", f"run-{model_name}",
            ]
        )

        assert args.model == model_name


def test_train_cli_accepts_config_without_model_or_input() -> None:
    args = parse_args(["--config", "configs/random_forest.yml"])

    assert args.config == Path("configs/random_forest.yml")
    assert args.model is None
    assert args.input_path is None



def test_train_cli_config_smoke(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.csv"
    _write_dataset(dataset, rows=60, include_client=True)
    output_root = tmp_path / "outputs"
    config_path = tmp_path / "historical.yml"
    _write_historical_config(config_path, dataset=dataset, output_root=output_root, run_name="config-smoke")

    subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "--config", str(config_path),
        ],
        check=True,
    )

    run_dir = output_root / "runs" / "config-smoke"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert (run_dir / "model.joblib").exists()
    assert manifest["model_name"] == "historical_host_service"


def test_train_cli_run_name_overrides_config(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.csv"
    _write_dataset(dataset, rows=60, include_client=True)
    output_root = tmp_path / "outputs"
    config_path = tmp_path / "historical.yml"
    _write_historical_config(config_path, dataset=dataset, output_root=output_root, run_name="from-config")

    subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "--config", str(config_path),
            "--run-name", "from-cli",
        ],
        check=True,
    )

    assert (output_root / "runs" / "from-cli" / "manifest.json").exists()
    assert not (output_root / "runs" / "from-config" / "manifest.json").exists()


def test_run_all_experiments_uses_train_config_entrypoint() -> None:
    script = Path("scripts/run_all_experiments.sh").read_text(encoding="utf-8")

    assert "scripts/train.py --config" in script
    assert "scripts/run_experiment.py" not in script





def test_train_cli_rejects_removed_out_of_core_arguments() -> None:
    removed = ["--client-name", "--source-manifest", "--thresholds", "--min-precision", "--num-boost-round", "--chunksize", "--log-mlflow", "--output-root", "--split-ratio", "--threshold"]
    for argument in removed:
        with pytest.raises(SystemExit):
            parse_args(["--model", "xgboost", "--input-path", "dataset.parquet", argument, "value"])


@pytest.mark.parametrize(
    ("model_name", "params"),
    [
        ("xgboost", {"n_estimators": 2, "max_depth": 2, "enable_categorical": True, "tree_method": "hist", "n_jobs": 1}),
        ("lightgbm", {"n_estimators": 2, "num_leaves": 4, "verbosity": -1, "n_jobs": 1}),
    ],
)
def test_tree_models_train_through_normal_flow_from_parquet(tmp_path: Path, model_name: str, params: dict[str, object]) -> None:
    dataset = tmp_path / "dataset.parquet"
    records = []
    for index in range(80):
        records.append({"timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=5 * index), "Host": f"h{index % 4}", "Service": f"s{index % 3}", "is_alerta_actual": 0, "time_sin": (index % 10) / 10, "target_future_30m": int(index % 5 == 0)})
    pd.DataFrame(records).to_parquet(dataset, index=False)

    summary = run_experiment(ExperimentConfig(experiment_name=model_name, output_root=tmp_path / "outputs", run_name=model_name, data=DataConfig(input_path=dataset, split_ratio=0.8, train_filter="all", evaluation_filter="all"), model=ModelConfig(name=model_name, params=params)))

    assert summary.model_name == model_name
    assert summary.rows_train_model == 64
    assert summary.rows_test == 16
    assert (summary.run_dir / "model.joblib").exists()
    assert (summary.run_dir / "manifest.json").exists()


def test_train_cli_always_enables_mlflow_without_overriding_tracking_settings(monkeypatch) -> None:
    args = parse_args(["--config", "configs/random_forest.yml"])
    captured = {}
    monkeypatch.setattr("alertas_tfg.train_cli.config_from_yaml", lambda path: ExperimentConfig(tracking=TrackingConfig(enabled=False, tracking_uri="sqlite:///custom.db", experiment_name="custom", log_model=False)))
    monkeypatch.setattr("alertas_tfg.train_cli.run_experiment", lambda config: captured.setdefault("config", config) or None)
    monkeypatch.setattr("alertas_tfg.train_cli.print_experiment_summary", lambda summary: None)

    from alertas_tfg.train_cli import run_config_experiment
    run_config_experiment(args)

    tracking = captured["config"].tracking
    assert tracking.enabled is True
    assert tracking.tracking_uri == "sqlite:///custom.db"
    assert tracking.experiment_name == "custom"
    assert tracking.log_model is False
