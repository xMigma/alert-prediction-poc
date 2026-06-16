from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from joblib import load
import pandas as pd

from alertas_tfg.artifacts import write_json
from alertas_tfg.explainability.mlflow import log_shap_artifacts_to_mlflow
from alertas_tfg.explainability.shap_core import (
    build_explainer,
    build_importance_frame,
    encode_shap_frame,
    normalise_shap_values,
    sample_explanation_rows,
    sample_frame,
    write_summary_plot,
)
from alertas_tfg.features import (
    TARGET_COLUMN,
    apply_row_filter,
    load_dataset,
    select_feature_frame,
    split_temporally,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShapExplanationSummary:
    run_name: str
    run_dir: Path
    shap_dir: Path
    importance_path: Path
    metadata_path: Path
    bar_plot_path: Path
    beeswarm_plot_path: Path
    rows_explained: int
    rows_background: int
    explainer_type: str


def explain_run_with_shap(
    *,
    run_dir: Path,
    sample_size: int = 2000,
    background_size: int = 500,
    random_state: int = 42,
    log_to_mlflow: bool = True,
) -> ShapExplanationSummary:
    artifact = _load_model_artifact(run_dir)
    model = artifact["model"]
    feature_columns = list(artifact["feature_columns"])
    config = artifact.get("config") or {}
    run_name = str(config.get("run_name") or run_dir.name)
    model_name = str((config.get("model") or {}).get("name") or type(model).__name__)
    data_config = config.get("data") or {}
    input_path = data_config.get("input_path")
    if not input_path:
        raise ValueError(f"No se encontro config.data.input_path en {run_dir / 'model.joblib'}")

    evaluation_filter = str(data_config.get("evaluation_filter", "current_ok_only"))
    X_eval, y_eval = _build_explanation_frame(
        input_path=Path(input_path),
        feature_columns=feature_columns,
        split_ratio=float(data_config.get("split_ratio", 0.8)),
        evaluation_filter=evaluation_filter,
        max_rows=data_config.get("max_rows"),
    )
    if X_eval.empty:
        raise ValueError(f"No quedan filas tras aplicar evaluation_filter={evaluation_filter!r}")

    sample, sample_target_counts = sample_explanation_rows(X_eval, y_eval, sample_size, random_state)
    background = sample_frame(X_eval, min(background_size, len(X_eval)), random_state)
    encoded_sample = encode_shap_frame(sample, X_eval)
    explainer, explainer_type = build_explainer(
        model=model,
        background=encode_shap_frame(background, X_eval),
        model_template=X_eval,
        feature_columns=feature_columns,
    )
    logger.info(
        "Calculando SHAP run=%s model=%s rows_sample=%s rows_background=%s explainer=%s",
        run_name,
        model_name,
        len(sample),
        len(background),
        explainer_type,
    )
    values = normalise_shap_values(explainer(encoded_sample))
    importance = build_importance_frame(feature_columns, values)

    shap_dir = run_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    importance_path = shap_dir / "shap_importance.csv"
    metadata_path = shap_dir / "shap_metadata.json"
    bar_plot_path = shap_dir / "shap_summary_bar.png"
    beeswarm_plot_path = shap_dir / "shap_summary_beeswarm.png"
    importance.to_csv(importance_path, index=False)
    write_summary_plot(values=values, sample=encoded_sample, path=bar_plot_path, plot_type="bar")
    write_summary_plot(values=values, sample=encoded_sample, path=beeswarm_plot_path, plot_type=None)
    write_json(
        metadata_path,
        {
            "run_name": run_name,
            "run_dir": str(run_dir),
            "model_name": model_name,
            "model_type": f"{type(model).__module__}.{type(model).__name__}",
            "dataset_path": str(input_path),
            "feature_count": len(feature_columns),
            "sample_size": int(sample_size),
            "background_size": int(background_size),
            "rows_available": int(len(X_eval)),
            "rows_explained": int(len(sample)),
            "rows_background": int(len(background)),
            "sample_target_counts": sample_target_counts,
            "random_state": int(random_state),
            "evaluation_filter": evaluation_filter,
            "explainer_type": explainer_type,
            "artifacts": {
                "importance": str(importance_path),
                "summary_bar": str(bar_plot_path),
                "summary_beeswarm": str(beeswarm_plot_path),
            },
        },
    )
    if log_to_mlflow:
        log_shap_artifacts_to_mlflow(run_dir=run_dir, run_name=run_name, shap_dir=shap_dir, config=config)
    return ShapExplanationSummary(
        run_name=run_name,
        run_dir=run_dir,
        shap_dir=shap_dir,
        importance_path=importance_path,
        metadata_path=metadata_path,
        bar_plot_path=bar_plot_path,
        beeswarm_plot_path=beeswarm_plot_path,
        rows_explained=len(sample),
        rows_background=len(background),
        explainer_type=explainer_type,
    )


def _load_model_artifact(run_dir: Path) -> dict[str, Any]:
    model_path = run_dir / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"No existe el artefacto de modelo: {model_path}")
    artifact = load(model_path)
    required = {"model", "feature_columns", "config"}
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"El artefacto {model_path} no contiene claves requeridas: {sorted(missing)}")
    return artifact


def _build_explanation_frame(
    *,
    input_path: Path,
    feature_columns: list[str],
    split_ratio: float,
    evaluation_filter: str,
    max_rows: int | None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    df = load_dataset(input_path)
    if max_rows is not None and len(df) > int(max_rows):
        df = df.sort_values("timestamp").tail(int(max_rows)).reset_index(drop=True)
    split = split_temporally(df, split_ratio)
    eval_df = apply_row_filter(split.test_df, evaluation_filter)
    y = eval_df[TARGET_COLUMN].astype("int8") if TARGET_COLUMN in eval_df.columns else None
    return select_feature_frame(eval_df, feature_columns), y
