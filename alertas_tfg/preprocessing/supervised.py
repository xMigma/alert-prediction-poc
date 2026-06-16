from __future__ import annotations

from collections.abc import Mapping
import logging

import numpy as np
import pandas as pd

from alertas_tfg.preprocessing.config import DEFAULT_WINDOWS, PreprocessingConfig
from alertas_tfg.preprocessing.events import add_status_flags, prepare_raw_events
from alertas_tfg.preprocessing.io import load_raw_alerts
from alertas_tfg.preprocessing.timeseries import reconstruct_time_series


logger = logging.getLogger(__name__)


def build_preprocessed_alerts(
    raw: pd.DataFrame | None = None,
    config: PreprocessingConfig | None = None,
) -> pd.DataFrame:
    """Construye el dataset supervisado desde raw recibido o CSV raw del cliente."""
    config = config or PreprocessingConfig()
    logger.info("Iniciando preprocesamiento para client=%s", config.client)
    if raw is None:
        raw = load_raw_alerts(config)
    else:
        logger.info("Usando dataframe raw recibido con shape=%s", raw.shape)

    final = build_supervised_dataset_from_raw(raw, config)
    logger.info("Preprocesamiento finalizado para client=%s shape=%s", config.client, final.shape)
    return final


def build_supervised_dataset_from_raw(raw: pd.DataFrame, config: PreprocessingConfig) -> pd.DataFrame:
    """Construye el dataset supervisado con el flujo completo visible de arriba abajo."""
    logger.info("Construyendo dataset supervisado desde raw shape=%s", raw.shape)

    # 1. Limpieza raw: columnas, timestamp, invalidos y duplicados.
    events = prepare_raw_events(raw)

    # 2. Reconstruccion regular por Host/Service a la frecuencia configurada.
    series = reconstruct_time_series(events, frequency=config.frequency)

    # 3. Estado actual binario: alerta vs OK.
    series = add_status_flags(series, alert_statuses=config.alert_statuses)

    # 4. Variables temporales del timestamp.
    features = add_time_features(series)

    # 5. Historial reciente por host y por host/servicio.
    features = add_rolling_alert_features(features, windows=config.windows)

    # 6. Target supervisado: alerta en los proximos pasos de horizonte.
    dataset = add_future_target(features, horizon_steps=config.horizon_steps)

    # 7. Contrato final: sin Status, ordenado y con categoricas compactas.
    return finalize_preprocessed_frame(dataset)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Anade variables temporales derivadas del timestamp."""
    logger.info("Anadiendo features temporales")
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="raise")
    out["minute"] = out["timestamp"].dt.minute
    out["hour"] = out["timestamp"].dt.hour
    out["day"] = out["timestamp"].dt.dayofweek
    out["is_weekend"] = out["day"].isin([5, 6]).astype("int8")
    out["time_float"] = out["hour"] + out["minute"] / 60
    out["time_sin"] = np.sin(2 * np.pi * out["time_float"] / 24)
    out["time_cos"] = np.cos(2 * np.pi * out["time_float"] / 24)
    for day in range(1, 7):
        out[f"day_{day}"] = (out["day"] == day).astype("int8")
    out = out.drop(columns=["time_float", "hour", "minute", "day"])
    logger.info("Features temporales anadidas shape=%s", out.shape)
    return out


def add_rolling_alert_features(
    df: pd.DataFrame,
    windows: Mapping[str, int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Calcula historicos recientes de alertas por host y por host/servicio."""
    logger.info("Calculando features rolling para windows=%s", dict(windows))
    out = df.sort_values(["Host", "timestamp"]).reset_index(drop=True).copy()
    for label, window in windows.items():
        group = out.groupby("Host")["is_alerta_actual"]
        alerts_col = f"alerts_last_{label}"
        obs_col = f"obs_last_{label}"
        out[alerts_col] = group.transform(lambda s: s.rolling(window=window, min_periods=1).sum())
        out[obs_col] = group.transform(lambda s: s.rolling(window=window, min_periods=1).count())
        out[f"ratio_last_{label}"] = out[alerts_col] / out[obs_col]
        out = out.drop(columns=[obs_col])

    out = out.sort_values(["Host", "Service", "timestamp"]).reset_index(drop=True)
    for label, window in windows.items():
        group = out.groupby(["Host", "Service"])["is_alerta_actual"]
        alerts_col = f"alerts_hs_last_{label}"
        obs_col = f"obs_hs_last_{label}"
        out[alerts_col] = group.transform(lambda s: s.rolling(window=window, min_periods=1).sum())
        out[obs_col] = group.transform(lambda s: s.rolling(window=window, min_periods=1).count())
        out[f"ratio_hs_last_{label}"] = out[alerts_col] / out[obs_col]
        out = out.drop(columns=[obs_col])
    logger.info("Features rolling anadidas shape=%s", out.shape)
    return out


def target_alerta_en_prox_horizon(alert_series: pd.Series, horizon_steps: int) -> pd.Series:
    """Indica si aparece alguna alerta en los siguientes ``horizon_steps`` pasos."""
    is_alerta = alert_series.astype("int8")
    return (
        is_alerta.shift(-1)
        .rolling(window=horizon_steps, min_periods=horizon_steps)
        .max()
        .shift(-(horizon_steps - 1))
    )


def add_future_target(df: pd.DataFrame, horizon_steps: int) -> pd.DataFrame:
    """Crea el target supervisado de alerta futura por ``Host``/``Service``."""
    logger.info("Anadiendo target futuro con horizon_steps=%s", horizon_steps)
    out = df.copy()
    out["target_future_30m"] = (
        out.groupby(["Host", "Service"])["is_alerta_actual"]
        .transform(lambda s: target_alerta_en_prox_horizon(s, horizon_steps))
    )
    out = out.dropna(subset=["target_future_30m"]).copy()
    out["target_future_30m"] = out["target_future_30m"].astype("int8")
    logger.info(
        "Target futuro anadido shape=%s, target_counts=%s",
        out.shape,
        out["target_future_30m"].value_counts(dropna=False).sort_index().to_dict(),
    )
    return out


def finalize_preprocessed_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena el dataset final y ajusta tipos ligeros para columnas categoricas."""
    logger.info("Finalizando dataframe preprocesado")
    out = df.drop(columns=["Status"], errors="ignore").copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="raise")
    out = out.sort_values("timestamp").reset_index(drop=True)
    categorical_columns = out.select_dtypes(include=["object"]).columns.tolist()
    for column in categorical_columns:
        out[column] = out[column].astype("category")
    logger.info("Dataframe final shape=%s, categorical_columns=%s", out.shape, categorical_columns)
    return out
