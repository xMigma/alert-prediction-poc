from __future__ import annotations

from collections.abc import Iterable
import logging

import pandas as pd

from alertas_tfg.preprocessing.config import DEFAULT_ALERT_STATUSES, RAW_COLUMNS_TO_DROP


logger = logging.getLogger(__name__)


def prepare_raw_events(raw: pd.DataFrame) -> pd.DataFrame:
    """Limpia eventos raw Centreon antes de reconstruir series temporales."""
    logger.info("Preparando eventos raw shape=%s", raw.shape)
    df = raw.copy()
    df.columns = [str(column).strip() for column in df.columns]

    lower_to_original = {column.lower(): column for column in df.columns}
    rename = {}
    for canonical in ("timestamp", "Host", "Service", "Status"):
        key = canonical.lower()
        if canonical not in df.columns and key in lower_to_original:
            rename[lower_to_original[key]] = canonical
    df = df.rename(columns=rename)

    if "timestamp" not in df.columns and {"Day", "Time"}.issubset(df.columns):
        df["timestamp"] = pd.to_datetime(
            df["Day"].astype(str) + " " + df["Time"].astype(str),
            errors="coerce",
        )
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    missing = sorted({"timestamp", "Host", "Service", "Status"} - set(df.columns))
    if missing:
        raise ValueError(f"Faltan columnas raw obligatorias: {missing}")

    df = df.drop(columns=[col for col in RAW_COLUMNS_TO_DROP if col in df.columns])
    df = df.dropna(subset=["Host", "Service", "timestamp", "Status"]).copy()
    df["Host"] = df["Host"].astype(str)
    df["Service"] = df["Service"].astype(str)
    df = df.sort_values(["Host", "Service", "timestamp"])
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Host", "Service", "timestamp"], keep="last")
    logger.info(
        "Eventos preparados shape=%s, claves_duplicadas_descartadas=%s",
        df.shape,
        before_dedup - len(df),
    )
    return df


def prepare_raw_alert_events(
    raw: pd.DataFrame,
    alert_statuses: Iterable[str] = DEFAULT_ALERT_STATUSES,
) -> pd.DataFrame:
    """Limpia raw Centreon y lo deja como eventos binarios para co-ocurrencia."""
    cleaned = prepare_raw_events(raw)
    statuses = {str(status).upper().strip() for status in alert_statuses}
    current_status = cleaned["Status"].fillna("OK").astype(str).str.upper().str.strip()

    events = cleaned[["timestamp", "Host", "Service"]].copy()
    events["alerta"] = current_status.isin(statuses).astype("int8")
    return events


def add_status_flags(
    df: pd.DataFrame,
    alert_statuses: Iterable[str] = DEFAULT_ALERT_STATUSES,
) -> pd.DataFrame:
    """Marca si el estado actual debe considerarse alerta."""
    logger.info("Marcando estados de alerta con alert_statuses=%s", tuple(alert_statuses))
    out = df.copy()
    statuses = {str(status).upper().strip() for status in alert_statuses}
    current_status = out["Status"].fillna("OK").astype(str).str.upper().str.strip()
    out["Status"] = current_status
    out["is_alerta_actual"] = current_status.isin(statuses).astype("int8")
    logger.info(
        "Flags de alerta creados: alertas=%s, no_alertas=%s",
        int(out["is_alerta_actual"].sum()),
        int((out["is_alerta_actual"] == 0).sum()),
    )
    return out
