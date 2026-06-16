from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap


logger = logging.getLogger(__name__)


def sample_explanation_rows(
    df: pd.DataFrame,
    target: pd.Series | None,
    sample_size: int,
    random_state: int,
) -> tuple[pd.DataFrame, dict[str, int] | None]:
    if sample_size <= 0:
        raise ValueError("sample_size debe ser mayor que 0")
    if target is None or target.nunique(dropna=True) < 2:
        sample = sample_frame(df, sample_size, random_state)
        counts = None if target is None else _target_counts(target.reindex(sample.index))
        return sample, counts

    target = target.reindex(df.index).astype("int8")
    zeros = _sample_index(target[target.eq(0)].index, sample_size // 2 + sample_size % 2, random_state)
    ones = _sample_index(target[target.eq(1)].index, sample_size // 2, random_state + 1)
    selected = zeros.union(ones, sort=False)
    missing = min(sample_size, len(df)) - len(selected)
    if missing > 0:
        remaining = df.index.difference(selected, sort=False)
        selected = selected.union(_sample_index(remaining, missing, random_state + 2), sort=False)

    sample = df.loc[selected].sort_index()
    counts = _target_counts(target.loc[sample.index])
    logger.info(
        "Muestra SHAP balanceada por target: target_0=%s target_1=%s rows=%s",
        counts.get("0", 0),
        counts.get("1", 0),
        len(sample),
    )
    return sample, counts


def sample_frame(df: pd.DataFrame, sample_size: int, random_state: int) -> pd.DataFrame:
    if sample_size <= 0:
        raise ValueError("sample_size debe ser mayor que 0")
    if len(df) <= sample_size:
        return df.copy()
    return df.sample(n=sample_size, random_state=random_state).sort_index()


def build_explainer(
    *,
    model: Any,
    background: pd.DataFrame,
    model_template: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[Any, str]:
    if not hasattr(model, "predict_proba"):
        raise ValueError("El modelo no expone predict_proba; esta version de XAI no puede explicarlo.")

    def predict_alert_probability(encoded_data: Any) -> np.ndarray:
        probabilities = model.predict_proba(decode_shap_frame(encoded_data, feature_columns, model_template))
        classes = list(getattr(model, "classes_", [0, 1]))
        return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(probabilities), dtype=float)

    return shap.Explainer(predict_alert_probability, background), "model_agnostic_encoded"


def encode_shap_frame(frame: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    encoded = frame.copy()
    for column in encoded.columns:
        encoded[column] = _encode_column(encoded[column], template[column])
    return encoded


def decode_shap_frame(data: Any, feature_columns: list[str], template: pd.DataFrame) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data[feature_columns].copy()
    else:
        frame = pd.DataFrame(data, columns=feature_columns)
    for column in frame.columns:
        frame[column] = _decode_column(frame[column], template[column])
    return frame


def normalise_shap_values(shap_values: Any) -> np.ndarray:
    values = getattr(shap_values, "values", shap_values)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.ndim != 2:
        raise ValueError(f"SHAP values debe ser una matriz 2D, recibido shape={values.shape}")
    return values


def build_importance_frame(feature_columns: list[str], values: np.ndarray) -> pd.DataFrame:
    if values.shape[1] != len(feature_columns):
        raise ValueError(
            "El numero de columnas SHAP no coincide con las features: "
            f"values={values.shape[1]} features={len(feature_columns)}"
        )
    return (
        pd.DataFrame({"feature": feature_columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def write_summary_plot(
    *,
    values: np.ndarray,
    sample: pd.DataFrame,
    path: Path,
    plot_type: str | None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure()
    shap.summary_plot(values, sample, plot_type=plot_type, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def _encode_column(values: pd.Series, template: pd.Series) -> pd.Series:
    if isinstance(template.dtype, pd.CategoricalDtype):
        return pd.Categorical(values, categories=template.cat.categories).codes.astype(float)
    if template.dtype == object:
        categories = pd.Index(template.dropna().astype(str).unique())
        return pd.Categorical(values.astype(str), categories=categories).codes.astype(float)
    return pd.to_numeric(values, errors="coerce").astype(float)


def _decode_column(values: pd.Series, template: pd.Series) -> pd.Series:
    if isinstance(template.dtype, pd.CategoricalDtype):
        categories = template.cat.categories
        return pd.Series(pd.Categorical(_take_categories(values, categories), categories=categories), index=values.index)
    if template.dtype == object:
        categories = pd.Index(template.dropna().astype(str).unique())
        return pd.Series(_take_categories(values, categories), index=values.index, dtype=object)
    return pd.to_numeric(values, errors="coerce")


def _take_categories(values: pd.Series, categories: pd.Index) -> pd.Index:
    if len(categories) == 0:
        return pd.Index([None] * len(values))
    codes = pd.to_numeric(values, errors="coerce").fillna(0).round().astype(int).clip(0, len(categories) - 1)
    return categories.take(codes)


def _sample_index(index: pd.Index, size: int, random_state: int) -> pd.Index:
    if size <= 0:
        return pd.Index([])
    if len(index) <= size:
        return index
    return pd.Series(index).sample(n=size, random_state=random_state).pipe(pd.Index)


def _target_counts(target: pd.Series) -> dict[str, int]:
    counts = target.value_counts().to_dict()
    return {str(label): int(counts.get(label, 0)) for label in (0, 1)}
