from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def available_model_names() -> tuple[str, ...]:
    return (
        "historical_host_service",
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "lightgbm",
        "catboost",
        "xgboost",
    )


def build_model(model_name: str, params: Mapping[str, Any] | None = None) -> Any:
    params_dict = dict(params or {})
    if model_name == "historical_host_service":
        return HistoricalHostServiceBaseline(**params_dict)
    if model_name == "logistic_regression":
        return make_pipeline(
            categorical_preprocessor(),
            StandardScaler(with_mean=False),
            LogisticRegression(**params_dict),
        )
    if model_name == "random_forest":
        return make_pipeline(
            categorical_preprocessor(),
            RandomForestClassifier(**params_dict),
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**params_dict)
    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise RuntimeError("LightGBM no esta instalado. Ejecuta `.venv/bin/pip install -e .`.") from exc
        return LGBMClassifier(**params_dict)
    if model_name == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise RuntimeError("CatBoost no esta instalado. Ejecuta `.venv/bin/pip install -e .`.") from exc
        return make_pipeline(
            categorical_preprocessor(),
            CatBoostClassifier(**params_dict),
        )
    if model_name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise RuntimeError("XGBoost no esta instalado. Ejecuta `.venv/bin/pip install -e .`.") from exc
        return XGBClassifier(**params_dict)
    available = ", ".join(available_model_names())
    raise ValueError(f"Modelo desconocido {model_name!r}. Disponibles: {available}")


def categorical_preprocessor() -> Any:
    return make_column_transformer(
        (
            OneHotEncoder(handle_unknown="ignore"),
            make_column_selector(dtype_include=["category", "object"]),
        ),
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


class HistoricalHostServiceBaseline(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        host_column: str = "Host",
        service_column: str = "Service",
        smoothing: float = 10.0,
    ) -> None:
        self.host_column = host_column
        self.service_column = service_column
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HistoricalHostServiceBaseline:
        data = X[[self.host_column, self.service_column]].copy()
        data["_target"] = pd.Series(y).astype(float).to_numpy()
        self.classes_ = np.array([0, 1], dtype=np.int8)
        self.global_rate_ = float(data["_target"].mean())
        self.group_rates_ = {}
        for key, group in data.groupby([self.host_column, self.service_column], observed=False):
            count = len(group)
            positives = float(group["_target"].sum())
            rate = (positives + self.smoothing * self.global_rate_) / (count + self.smoothing)
            self.group_rates_[tuple(str(value) for value in key)] = float(rate)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probabilities = []
        for _, row in X.iterrows():
            key = (str(row[self.host_column]), str(row[self.service_column]))
            probabilities.append(self.group_rates_.get(key, self.global_rate_))
        p_alert = np.asarray(probabilities, dtype=float)
        return np.column_stack([1 - p_alert, p_alert])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int8)
