from __future__ import annotations

import logging

import pandas as pd


logger = logging.getLogger(__name__)


def reconstruct_time_series(events: pd.DataFrame, frequency: str = "5min") -> pd.DataFrame:
    """Reconstruye una serie regular para cada par ``Host``/``Service``."""
    if events.empty:
        raise ValueError("No se puede reconstruir una serie vacia")

    start = events["timestamp"].min().floor(frequency)
    end = events["timestamp"].max().ceil(frequency)
    full_range = pd.date_range(start=start, end=end, freq=frequency)
    entity_count = events[["Host", "Service"]].drop_duplicates().shape[0]
    logger.info(
        "Reconstruyendo %s series Host/Service desde %s hasta %s con frecuencia=%s",
        entity_count,
        start,
        end,
        frequency,
    )

    def reconstruct_group(group: pd.DataFrame) -> pd.DataFrame:
        host, service = group.name
        base = (
            group.sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .set_index("timestamp")
        )
        out = pd.DataFrame(index=full_range)
        out["Host"] = host
        out["Service"] = service
        out["Status"] = base["Status"].reindex(full_range, method="ffill").fillna("OK")
        return out

    reconstructed = (
        events.groupby(["Host", "Service"], group_keys=False)
        .apply(reconstruct_group, include_groups=False)
        .rename_axis("timestamp")
        .reset_index()
    )
    logger.info("Serie temporal reconstruida shape=%s", reconstructed.shape)
    return reconstructed


def reconstruct_binary_alert_series(events: pd.DataFrame, frequency: str = "5min") -> pd.DataFrame:
    """Reconstruye una serie regular binaria para cada ``Host``/``Service``."""
    if events.empty:
        raise ValueError("No se puede reconstruir una serie vacia")

    work = events[["timestamp", "Host", "Service", "alerta"]].copy()
    if "Service_label" in events.columns:
        work["Service_label"] = events["Service_label"].to_numpy()

    start = work["timestamp"].min().floor(frequency)
    end = work["timestamp"].max().ceil(frequency)
    full_range = pd.date_range(start, end, freq=frequency)
    pieces = []

    label_lookup = {}
    if "Service_label" in work.columns:
        label_lookup = work.drop_duplicates("Service").set_index("Service")["Service_label"].to_dict()

    for (host, service), group in work.sort_values("timestamp").groupby(["Host", "Service"]):
        base = group.drop_duplicates("timestamp", keep="last").set_index("timestamp")
        alerta = base["alerta"].reindex(full_range, method="ffill").fillna(0).astype("int8")
        frame = pd.DataFrame(
            {
                "timestamp": full_range,
                "Host": host,
                "Service": service,
                "alerta": alerta.to_numpy(),
            }
        )
        if label_lookup:
            frame["Service_label"] = label_lookup.get(service, service)
        pieces.append(frame)

    if not pieces:
        raise ValueError("No hay eventos suficientes para reconstruir series temporales.")
    return pd.concat(pieces, ignore_index=True)
