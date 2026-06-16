from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from alertas_tfg.preprocessing.config import PreprocessingConfig


logger = logging.getLogger(__name__)


def clean_alerts_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV raw de Centreon y crea la columna temporal del pipeline."""
    logger.debug("Leyendo CSV raw: %s", path)
    with path.open("r", encoding="utf-8", errors="replace") as file:
        lines = file.readlines()

    header_idx = next(
        i
        for i, line in enumerate(lines)
        if line.strip().startswith(
            "Day;Time;Host;Address;Service;Status;Type;Retry;Output;Contact;Cmd"
        )
    )

    df = pd.read_csv(path, sep=";", skiprows=header_idx, quotechar='"', engine="python")
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed", na=False)]
    df.columns = df.columns.str.strip()
    df["timestamp"] = pd.to_datetime(
        df["Day"] + " " + df["Time"],
        format="%Y/%m/%d %H:%M:%S",
        errors="coerce",
    )
    logger.debug("CSV raw cargado: %s shape=%s", path.name, df.shape)
    return df


def load_raw_alerts(config: PreprocessingConfig) -> pd.DataFrame:
    """Carga y concatena todos los CSV raw configurados para un cliente."""
    files = sorted(config.raw_dir.glob(config.raw_pattern))
    if not files:
        raise FileNotFoundError(f"No hay ficheros {config.raw_pattern!r} en {config.raw_dir}")
    logger.info(
        "Encontrados %s ficheros raw en %s para client=%s",
        len(files),
        config.raw_dir,
        config.client,
    )
    logger.debug("Ficheros raw: %s", [path.name for path in files])
    raw = pd.concat(
        [clean_alerts_csv(path).assign(source_file=path.name) for path in files],
        ignore_index=True,
    )
    logger.info("Raw cargado shape=%s", raw.shape)
    return raw


def read_alert_events_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV de alertas raw o preprocesado."""
    with path.open("r", encoding="utf-8", errors="replace") as file:
        preview = [line for _, line in zip(range(200), file)]

    header_idx = next(
        (
            index
            for index, line in enumerate(preview)
            if line.strip().startswith("Day;Time;Host;Address;Service;Status")
        ),
        None,
    )
    if header_idx is not None:
        df = pd.read_csv(path, sep=";", skiprows=header_idx, quotechar='"', engine="python")
        df = df.loc[:, ~df.columns.str.contains(r"^Unnamed", na=False)]
        df.columns = df.columns.str.strip()
        if "timestamp" not in df.columns and {"Day", "Time"}.issubset(df.columns):
            df["timestamp"] = pd.to_datetime(
                df["Day"].astype(str) + " " + df["Time"].astype(str),
                errors="coerce",
            )
        return df
    try:
        return pd.read_csv(path)
    except pd.errors.ParserError:
        return pd.read_csv(path, sep=";", engine="python")


def save_preprocessed_alerts(df: pd.DataFrame, config: PreprocessingConfig) -> Path:
    """Guarda el dataset en una carpeta versionada y devuelve el CSV generado."""
    run_dir = create_output_run_dir(config)
    output_path = run_dir / config.output_filename
    logger.info("Guardando dataset preprocesado en %s", output_path)
    df.to_csv(output_path, index=False)
    write_parquet_dataset(df, output_path)
    write_preprocessing_metadata(output_path, df, config)
    config.latest_path.write_text(f"{output_path.with_suffix('.parquet').resolve().as_posix()}\n", encoding="utf-8")
    logger.info("Puntero latest actualizado en %s", config.latest_path)
    return output_path


def write_parquet_dataset(df: pd.DataFrame, csv_path: Path) -> Path:
    parquet_path = csv_path.with_suffix(".parquet")
    df.to_parquet(parquet_path, index=False)
    return parquet_path


def write_parquet_dataset_from_csv(csv_path: Path, *, chunksize: int = 100_000) -> Path:
    parquet_path = csv_path.with_suffix(".parquet")
    writer: pq.ParquetWriter | None = None
    schema: pa.Schema | None = None
    try:
        for chunk in pd.read_csv(csv_path, chunksize=chunksize):
            table = pa.Table.from_pandas(chunk, preserve_index=False, schema=schema)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(parquet_path, schema)
            writer.write_table(table)
        if writer is None:
            pd.read_csv(csv_path).to_parquet(parquet_path, index=False)
    finally:
        if writer is not None:
            writer.close()
    return parquet_path


def create_output_run_dir(config: PreprocessingConfig) -> Path:
    """Crea una carpeta unica para una ejecucion de preprocesamiento."""
    config.output_runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = config.output_runs_dir / run_id
    run_dir.mkdir()
    logger.info("Creada carpeta de ejecucion %s", run_dir)
    return run_dir


def write_preprocessing_metadata(
    output_path: Path,
    df: pd.DataFrame,
    config: PreprocessingConfig,
) -> None:
    """Guarda informacion de trazabilidad junto al dataset versionado."""
    raw_files = sorted(path.name for path in config.raw_dir.glob(config.raw_pattern))
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "client": config.client,
        "frequency": config.frequency,
        "horizon_steps": config.horizon_steps,
        "raw_dir": config.raw_dir.as_posix(),
        "raw_pattern": config.raw_pattern,
        "raw_files": raw_files,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dataset_path": output_path.as_posix(),
        "parquet_dataset_path": output_path.with_suffix(".parquet").as_posix(),
    }
    output_path.with_name("metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Metadata de preprocesamiento guardada en %s", output_path.with_name("metadata.json"))


def resolve_latest_dataset_path(latest_path: Path) -> Path:
    if not latest_path.exists():
        raise FileNotFoundError(f"No existe el puntero latest: {latest_path}")
    target = latest_path.read_text(encoding="utf-8").strip()
    if not target:
        raise ValueError(f"El puntero de dataset esta vacio: {latest_path}")
    resolved = Path(target)
    return resolved if resolved.is_absolute() else latest_path.parent / resolved
