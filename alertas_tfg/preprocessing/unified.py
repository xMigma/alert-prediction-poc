from __future__ import annotations

from datetime import datetime, timezone
import csv
import heapq
import json
import logging
from pathlib import Path

import pandas as pd

from alertas_tfg.features import read_dataset
from alertas_tfg.preprocessing.config import PreprocessingConfig
from alertas_tfg.preprocessing.io import (
    create_output_run_dir,
    resolve_latest_dataset_path,
    write_parquet_dataset,
    write_parquet_dataset_from_csv,
)


logger = logging.getLogger(__name__)


def build_unified_preprocessed_alerts(
    clients: list[str],
    *,
    data_root: Path = Path("data/clients"),
) -> pd.DataFrame:
    """Concatena datasets preprocesados de clientes y anade ``Client`` como feature."""
    if not clients:
        raise ValueError("Debe indicarse al menos un cliente para unificar")

    frames = []
    for client in clients:
        config = PreprocessingConfig(client=client, data_root=data_root)
        dataset_path = resolve_latest_dataset_path(config.latest_path)
        logger.info("Cargando dataset preprocesado client=%s path=%s", client, dataset_path)
        df = read_dataset(dataset_path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
        df["Client"] = client
        frames.append(df)

    unified = pd.concat(frames, ignore_index=True)
    if "timestamp" in unified.columns:
        unified = unified.sort_values("timestamp").reset_index(drop=True)
    for column in unified.select_dtypes(include=["object"]).columns:
        unified[column] = unified[column].astype("category")
    logger.info("Dataset unificado creado clients=%s shape=%s", clients, unified.shape)
    return unified


def save_unified_preprocessed_alerts(
    df: pd.DataFrame,
    *,
    clients: list[str],
    data_root: Path = Path("data/clients"),
    output_client: str = "_unified",
    output_filename: str = "dataset.csv",
) -> Path:
    """Guarda el dataset unificado en la estructura processed/runs de ``output_client``."""
    config = PreprocessingConfig(
        client=output_client,
        data_root=data_root,
        output_filename=output_filename,
    )
    run_dir = create_output_run_dir(config)
    output_path = run_dir / config.output_filename
    logger.info("Guardando dataset unificado en %s", output_path)
    df.to_csv(output_path, index=False)
    write_parquet_dataset(df, output_path)
    write_unified_preprocessing_metadata(output_path, df, config, clients)
    config.latest_path.write_text(f"{output_path.with_suffix('.parquet').resolve().as_posix()}\n", encoding="utf-8")
    logger.info("Puntero latest unificado actualizado en %s", config.latest_path)
    return output_path


def save_unified_preprocessed_alerts_from_latest(
    clients: list[str],
    *,
    data_root: Path = Path("data/clients"),
    output_client: str = "_unified",
    output_filename: str = "dataset.csv",
) -> Path:
    """Unifica CSV preprocesados desde latest.txt en streaming y orden temporal."""
    if not clients:
        raise ValueError("Debe indicarse al menos un cliente para unificar")

    config = PreprocessingConfig(
        client=output_client,
        data_root=data_root,
        output_filename=output_filename,
    )
    source_paths = {}
    for client in clients:
        latest_path = PreprocessingConfig(client=client, data_root=data_root).latest_path
        source_path = resolve_latest_dataset_path(latest_path)
        csv_path = source_path.with_suffix(".csv") if source_path.suffix == ".parquet" else source_path
        if not csv_path.exists():
            raise FileNotFoundError(f"No existe el CSV hermano requerido para unificar: {csv_path}")
        source_paths[client] = csv_path
    run_dir = create_output_run_dir(config)
    output_path = run_dir / config.output_filename

    readers = []
    heap = []
    header: list[str] | None = None
    try:
        for sequence, client in enumerate(clients):
            file = source_paths[client].open("r", encoding="utf-8", newline="")
            reader = csv.reader(file)
            source_header = next(reader, None)
            if source_header is None:
                raise ValueError(f"Dataset preprocesado vacio: {source_paths[client]}")
            if header is None:
                header = source_header
            elif source_header != header:
                raise ValueError(f"Columnas incompatibles en {source_paths[client]}")
            readers.append((file, reader, client))
            row = next(reader, None)
            if row is not None:
                heapq.heappush(heap, (row[0], sequence, client, row, reader))

        if header is None:
            raise ValueError("No se pudo leer ninguna cabecera de dataset")

        rows = 0
        with output_path.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file)
            writer.writerow([*header, "Client"])
            while heap:
                _, sequence, client, row, reader = heapq.heappop(heap)
                writer.writerow([*row, client])
                rows += 1
                next_row = next(reader, None)
                if next_row is not None:
                    heapq.heappush(heap, (next_row[0], sequence, client, next_row, reader))
    finally:
        for file, _, _ in readers:
            file.close()

    write_parquet_dataset_from_csv(output_path)
    write_unified_preprocessing_metadata_from_sources(
        output_path,
        config=config,
        clients=clients,
        source_paths=source_paths,
        rows=rows,
        columns=[*header, "Client"],
    )
    config.latest_path.write_text(f"{output_path.with_suffix('.parquet').resolve().as_posix()}\n", encoding="utf-8")
    logger.info("Dataset unificado streaming guardado en %s rows=%s", output_path, rows)
    return output_path


def write_unified_preprocessing_metadata(
    output_path: Path,
    df: pd.DataFrame,
    config: PreprocessingConfig,
    clients: list[str],
) -> None:
    """Guarda trazabilidad del dataset unificado."""
    sources = {
        client: resolve_latest_dataset_path(
            PreprocessingConfig(client=client, data_root=config.data_root).latest_path
        ).as_posix()
        for client in clients
    }
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "client": config.client,
        "clients": clients,
        "source_latest_paths": {
            client: PreprocessingConfig(client=client, data_root=config.data_root).latest_path.as_posix()
            for client in clients
        },
        "source_dataset_paths": sources,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dataset_path": output_path.as_posix(),
        "parquet_dataset_path": output_path.with_suffix(".parquet").as_posix(),
    }
    output_path.with_name("metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Metadata de preprocesamiento unificado guardada en %s", output_path.with_name("metadata.json"))


def write_unified_preprocessing_metadata_from_sources(
    output_path: Path,
    *,
    config: PreprocessingConfig,
    clients: list[str],
    source_paths: dict[str, Path],
    rows: int,
    columns: list[str],
) -> None:
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "client": config.client,
        "clients": clients,
        "source_latest_paths": {
            client: PreprocessingConfig(client=client, data_root=config.data_root).latest_path.as_posix()
            for client in clients
        },
        "source_dataset_paths": {client: path.as_posix() for client, path in source_paths.items()},
        "rows": int(rows),
        "columns": columns,
        "dataset_path": output_path.as_posix(),
        "parquet_dataset_path": output_path.with_suffix(".parquet").as_posix(),
    }
    output_path.with_name("metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Metadata de preprocesamiento unificado guardada en %s", output_path.with_name("metadata.json"))


