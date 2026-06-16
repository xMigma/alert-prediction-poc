from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import dump, load

from alertas_tfg.cooccurrence.analysis import (
    COOCCURRENCE_COLUMNS,
    GROUP_COLUMNS,
    build_cooccurrence_groups,
    build_cooccurrence_ranking,
    executive_sentence,
)
from alertas_tfg.preprocessing.cooccurrence import build_cooccurrence_data_from_raw
from alertas_tfg.preprocessing.config import DEFAULT_ALERT_STATUSES
from alertas_tfg.preprocessing.io import read_alert_events_csv


@dataclass(frozen=True)
class CooccurrenceConfig:
    """Configuracion del analisis exploratorio de co-ocurrencia."""

    hostgroup: str = "Cliente_A"
    frequency: str = "5min"
    max_services: int = 12
    min_alert_rate: float = 0.002
    min_support: int = 5
    min_group_delta: float = 0.0
    min_group_jaccard: float = 0.0
    top_rows: int = 120
    alert_statuses: tuple[str, ...] = DEFAULT_ALERT_STATUSES


@dataclass
class CooccurrenceArtifact:
    """Artefacto consumido por la demo Streamlit de co-ocurrencia."""

    metadata: dict[str, Any]
    config: dict[str, Any]
    service_map: pd.DataFrame
    service_rates: pd.DataFrame
    cooccurrence_ranking: pd.DataFrame
    cooccurrence_groups: pd.DataFrame
    executive_summary: list[str] = field(default_factory=list)


def _metadata(raw: pd.DataFrame, data: Any, config: CooccurrenceConfig, input_source: str) -> dict[str, Any]:
    return {
        "analysis_type": "cooccurrence",
        "input_source": input_source,
        "rows_raw": int(len(raw)),
        "rows_events": int(len(data.events)),
        "rows_buckets": int(len(data.wide)),
        "hostgroup": config.hostgroup,
        "hosts": int(data.events["Host"].nunique()),
        "services_selected": int(len(data.service_map)),
        "pairs": 0,
        "groups": 0,
        "largest_group_size": 0,
        "start_timestamp": data.events["timestamp"].min().isoformat(),
        "end_timestamp": data.events["timestamp"].max().isoformat(),
    }


def build_cooccurrence_artifact_from_raw(
    raw: pd.DataFrame,
    config: CooccurrenceConfig,
    *,
    input_source: str,
) -> CooccurrenceArtifact:
    data = build_cooccurrence_data_from_raw(raw, config)
    ranking = build_cooccurrence_ranking(
        data.wide,
        data.service_map,
        min_support=config.min_support,
        top_rows=config.top_rows,
        sort_by="delta_max",
    )
    groups = build_cooccurrence_groups(
        ranking,
        min_support=config.min_support,
        min_delta=config.min_group_delta,
        min_jaccard=config.min_group_jaccard,
    )
    metadata = _metadata(raw, data, config, input_source)
    metadata["pairs"] = int(len(ranking))
    metadata["groups"] = int(len(groups))
    metadata["largest_group_size"] = int(groups["size"].max()) if not groups.empty else 0
    summary = [executive_sentence(row) for _, row in ranking.head(5).iterrows()]
    return CooccurrenceArtifact(
        metadata=metadata,
        config=asdict(config),
        service_map=data.service_map.reset_index(drop=True),
        service_rates=data.service_rates.reset_index(drop=True),
        cooccurrence_ranking=ranking.reset_index(drop=True),
        cooccurrence_groups=groups.reset_index(drop=True),
        executive_summary=summary,
    )


def build_cooccurrence_artifact(input_csv: Path, config: CooccurrenceConfig) -> CooccurrenceArtifact:
    """Construye el artefacto de co-ocurrencia desde un CSV raw explicito."""
    raw = read_alert_events_csv(input_csv)
    if "Status" not in raw.columns:
        raise ValueError("El artefacto de co-ocurrencia solo acepta CSV raw con columna `Status`.")
    return build_cooccurrence_artifact_from_raw(raw, config, input_source=str(input_csv))


def save_cooccurrence_artifact(artifact: CooccurrenceArtifact, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(artifact, path)
    return path


def load_cooccurrence_artifact(path: Path) -> CooccurrenceArtifact:
    artifact = load(path)
    if not isinstance(artifact, CooccurrenceArtifact):
        raise TypeError(f"El artefacto no es CooccurrenceArtifact: {type(artifact)!r}")
    if not hasattr(artifact, "cooccurrence_ranking"):
        raise TypeError("El artefacto no contiene ranking de co-ocurrencia; regeneralo.")
    if not hasattr(artifact, "cooccurrence_groups"):
        raise TypeError("El artefacto no contiene grupos de co-ocurrencia; regeneralo.")
    artifact.cooccurrence_ranking = artifact.cooccurrence_ranking.reindex(columns=COOCCURRENCE_COLUMNS)
    artifact.cooccurrence_groups = artifact.cooccurrence_groups.reindex(columns=GROUP_COLUMNS)
    return artifact
