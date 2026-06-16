from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from alertas_tfg.config import DataConfig, ExperimentConfig, ModelConfig
from alertas_tfg.experiments import run_experiment
import alertas_tfg.explainability.shap_core as shap_core
from alertas_tfg.explainability import explain_run_with_shap


class _FakeShapExplanation:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values


class _FakeShapExplainer:
    def __init__(self, model_or_predict_fn: object, background: pd.DataFrame) -> None:
        self.background = background

    def __call__(self, sample: pd.DataFrame) -> _FakeShapExplanation:
        values = np.tile(np.arange(1, sample.shape[1] + 1, dtype=float), (len(sample), 1))
        return _FakeShapExplanation(values)


def _fake_summary_plot(values: np.ndarray, sample: pd.DataFrame, plot_type: str | None = None, show: bool = False) -> None:
    import matplotlib.pyplot as plt

    plt.plot(np.abs(values).mean(axis=0))


def _install_fake_shap(monkeypatch) -> None:
    fake_shap = SimpleNamespace(Explainer=_FakeShapExplainer, summary_plot=_fake_summary_plot)
    monkeypatch.setitem(sys.modules, "shap", fake_shap)
    monkeypatch.setattr(shap_core, "shap", fake_shap)


def _write_dataset(path: Path) -> None:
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
    df.to_csv(path, index=False)


def _build_run(tmp_path: Path) -> Path:
    input_path = tmp_path / "dataset.csv"
    _write_dataset(input_path)
    summary = run_experiment(
        ExperimentConfig(
            experiment_name="xai_test",
            output_root=tmp_path / "outputs",
            run_name="xai-run",
            threshold=0.5,
            data=DataConfig(input_path=input_path, split_ratio=0.8, train_filter="all", evaluation_filter="all"),
            model=ModelConfig(
                name="historical_host_service",
                params={"host_column": "Host", "service_column": "Service", "smoothing": 10.0},
            ),
        )
    )
    return summary.run_dir


def test_explain_run_with_shap_writes_local_artifacts(tmp_path: Path, monkeypatch) -> None:
    _install_fake_shap(monkeypatch)
    run_dir = _build_run(tmp_path)

    summary = explain_run_with_shap(
        run_dir=run_dir,
        sample_size=8,
        background_size=4,
        log_to_mlflow=False,
    )

    importance = pd.read_csv(summary.importance_path)
    metadata = summary.metadata_path.read_text(encoding="utf-8")
    assert summary.run_name == "xai-run"
    assert summary.rows_explained == 8
    assert summary.rows_background == 4
    assert summary.explainer_type == "model_agnostic_encoded"
    assert summary.importance_path.exists()
    assert summary.metadata_path.exists()
    assert summary.bar_plot_path.exists()
    assert summary.beeswarm_plot_path.exists()
    assert importance["feature"].tolist() == ["time_cos", "time_sin", "Service", "Host"]
    assert '"explainer_type": "model_agnostic_encoded"' in metadata
    assert json.loads(metadata)["sample_target_counts"] == {"0": 4, "1": 4}


def test_explain_run_keeps_local_artifacts_when_mlflow_is_unavailable(tmp_path: Path, monkeypatch) -> None:
    _install_fake_shap(monkeypatch)
    monkeypatch.setitem(sys.modules, "mlflow", None)
    run_dir = _build_run(tmp_path)

    summary = explain_run_with_shap(
        run_dir=run_dir,
        sample_size=6,
        background_size=3,
        log_to_mlflow=True,
    )

    assert summary.importance_path.exists()
    assert summary.metadata_path.exists()
