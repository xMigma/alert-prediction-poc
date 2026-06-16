from __future__ import annotations

from dataclasses import dataclass
import re

import pandas as pd

from alertas_tfg.preprocessing.config import DEFAULT_ALERT_STATUSES
from alertas_tfg.preprocessing.events import prepare_raw_alert_events
from alertas_tfg.preprocessing.timeseries import reconstruct_binary_alert_series


@dataclass
class CooccurrenceData:
    events: pd.DataFrame
    series: pd.DataFrame
    wide: pd.DataFrame
    service_map: pd.DataFrame
    service_rates: pd.DataFrame


def canonical_service_key(service: str) -> str:
    key = str(service).strip().casefold()
    return re.sub(r"\s+", " ", key)


def service_display_labels(events: pd.DataFrame) -> dict[str, str]:
    service_names = events[["Service"]].copy()
    labels = (
        service_names.assign(
            Service_key=service_names["Service"].map(canonical_service_key),
            Service_display=service_names["Service"].astype(str).str.strip(),
        )
        .groupby(["Service_key", "Service_display"], observed=True)
        .size()
        .reset_index(name="count")
        .sort_values(["Service_key", "count", "Service_display"], ascending=[True, False, True])
        .drop_duplicates("Service_key")
    )
    return dict(zip(labels["Service_key"], labels["Service_display"]))


def build_cooccurrence_data_from_raw(raw: pd.DataFrame, config: object) -> CooccurrenceData:
    """Construye datos regulares de alertas actuales para co-ocurrencia."""
    alert_statuses = tuple(getattr(config, "alert_statuses", DEFAULT_ALERT_STATUSES))
    events = prepare_raw_alert_events(raw, alert_statuses=alert_statuses)

    labels = service_display_labels(events)
    events["Service"] = events["Service"].map(canonical_service_key)
    events["Service_label"] = events["Service"].map(labels).fillna(events["Service"])

    series = reconstruct_binary_alert_series(events, frequency=config.frequency)
    selected_services, service_rates = select_services(series, config)
    wide, service_map = pivot_services(series, selected_services)

    return CooccurrenceData(
        events=events,
        series=series,
        wide=wide,
        service_map=service_map,
        service_rates=service_rates,
    )


def service_alert_rates(reconstructed: pd.DataFrame) -> pd.DataFrame:
    labels = reconstructed.drop_duplicates("Service").set_index("Service")["Service_label"]
    rates = (
        reconstructed.groupby("Service")["alerta"]
        .agg(["mean", "sum", "count"])
        .sort_values(["mean", "sum"], ascending=False)
    )
    rates.insert(0, "label", rates.index.map(labels.to_dict()))
    return rates.reset_index()


def select_services(
    reconstructed: pd.DataFrame,
    config: object | None = None,
    *,
    max_services: int | None = None,
    min_alert_rate: float | None = None,
) -> tuple[list[str], pd.DataFrame]:
    if config is not None:
        max_services = int(getattr(config, "max_services"))
        min_alert_rate = float(getattr(config, "min_alert_rate"))
    max_services = 12 if max_services is None else max_services
    min_alert_rate = 0.002 if min_alert_rate is None else min_alert_rate

    rates = service_alert_rates(reconstructed)
    eligible = rates.loc[rates["mean"] >= min_alert_rate]
    selected_frame = eligible.head(max_services) if not eligible.empty else rates.head(max_services)
    services = selected_frame["Service"].astype(str).tolist()
    if len(services) < 2:
        raise ValueError("Se necesitan al menos dos servicios seleccionables para calcular co-ocurrencias.")
    return services, rates


def safe_service_name(service: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", str(service).strip().lower()).strip("_")
    return name or "service"


def unique_service_node_names(services: list[str]) -> dict[str, str]:
    used: dict[str, int] = {}
    mapping: dict[str, str] = {}
    for service in services:
        base = f"svc_{safe_service_name(service)}"
        index = used.get(base, 0)
        used[base] = index + 1
        mapping[service] = base if index == 0 else f"{base}_{index + 1}"
    return mapping


def pivot_services(reconstructed: pd.DataFrame, services: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = reconstructed.loc[reconstructed["Service"].isin(services)].copy()
    wide = subset.pivot_table(
        index=["Host", "timestamp"],
        columns="Service",
        values="alerta",
        aggfunc="max",
        fill_value=0,
    )
    rename = unique_service_node_names([str(service) for service in wide.columns])
    wide = wide.rename(columns=rename).reset_index()
    wide.columns.name = None
    if not wide.columns.is_unique:
        duplicates = wide.columns[wide.columns.duplicated()].tolist()
        raise ValueError(f"El pivot produjo columnas duplicadas: {duplicates}")

    label_lookup = subset.drop_duplicates("Service").set_index("Service")["Service_label"].to_dict()
    service_map = pd.DataFrame(
        {
            "service_key": list(rename.keys()),
            "service": [label_lookup.get(service, service) for service in rename.keys()],
            "node": list(rename.values()),
        }
    )
    return wide, service_map
