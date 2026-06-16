from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import pandas as pd


TARGET_COLUMN = "target_future_30m"
CURRENT_ALERT_COLUMN = "is_alerta_actual"
DEFAULT_NON_FEATURE_COLUMNS = (
    TARGET_COLUMN,
    CURRENT_ALERT_COLUMN,
    "timestamp",
)
CATEGORICAL_FEATURE_COLUMNS = ("Host", "Service", "Client")
INT8_FEATURE_COLUMNS = (
    TARGET_COLUMN,
    CURRENT_ALERT_COLUMN,
    "is_weekend",
    "day_1",
    "day_2",
    "day_3",
    "day_4",
    "day_5",
    "day_6",
)


@dataclass(frozen=True)
class DatasetSplit:
    train_df: pd.DataFrame
    test_df: pd.DataFrame


@dataclass(frozen=True)
class TrainingMatrix:
    X: pd.DataFrame
    y: pd.Series
    feature_columns: list[str]
    rows_after_filter: int


def load_dataset(path: str | bytes | PathLike[str], *, max_rows: int | None = None) -> pd.DataFrame:
    dataset_path = resolve_dataset_path(path)
    df = read_dataset(dataset_path, max_rows=max_rows)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
        if not df["timestamp"].is_monotonic_increasing:
            df = df.sort_values("timestamp").reset_index(drop=True)
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].astype("category")
    return df


def read_dataset(path: Path, *, max_rows: int | None = None) -> pd.DataFrame:
    if path.suffix == ".csv":
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        return pd.read_csv(path, dtype=_dataset_dtypes(columns), skiprows=_tail_skiprows(path, max_rows))
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        if max_rows is not None and max_rows > 0:
            df = df.tail(max_rows).reset_index(drop=True)
        return df.astype(_dataset_dtypes(df.columns.tolist()))
    raise ValueError(f"Formato de dataset no soportado: {path.suffix or path}")


def _tail_skiprows(dataset_path: Path, max_rows: int | None) -> range | None:
    if max_rows is None or max_rows <= 0:
        return None
    with dataset_path.open("rb") as file:
        total_lines = sum(1 for _ in file)
    data_rows = max(0, total_lines - 1)
    rows_to_skip = max(0, data_rows - max_rows)
    return range(1, rows_to_skip + 1) if rows_to_skip else None


def _dataset_dtypes(columns: list[str]) -> dict[str, str]:
    dtypes: dict[str, str] = {}
    for column in columns:
        if column in CATEGORICAL_FEATURE_COLUMNS:
            dtypes[column] = "category"
        elif column in INT8_FEATURE_COLUMNS:
            dtypes[column] = "int8"
        elif column != "timestamp":
            dtypes[column] = "float32"
    return dtypes


def resolve_dataset_path(path: str | bytes | PathLike[str]) -> Path:
    """Resuelve un dataset directo o un fichero puntero ``latest.txt``."""
    dataset_path = Path(path)
    if dataset_path.suffix == ".txt":
        target = dataset_path.read_text(encoding="utf-8").strip()
        if not target:
            raise ValueError(f"El puntero de dataset esta vacio: {dataset_path}")
        resolved = Path(target)
        return resolved if resolved.is_absolute() else dataset_path.parent / resolved
    return dataset_path


def take_temporal_sample(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df
    ordered = df if "timestamp" not in df.columns or df["timestamp"].is_monotonic_increasing else df.sort_values("timestamp")
    return ordered.tail(max_rows).reset_index(drop=True)


def split_temporally(df: pd.DataFrame, split_ratio: float) -> DatasetSplit:
    if not 0 < split_ratio < 1:
        raise ValueError("split_ratio debe estar entre 0 y 1")
    if "timestamp" in df.columns and not df["timestamp"].is_monotonic_increasing:
        ordered = df.sort_values("timestamp").reset_index(drop=True)
    else:
        ordered = df
    split_point = int(len(ordered) * split_ratio)
    if split_point <= 0 or split_point >= len(ordered):
        raise ValueError("split_ratio deja train o test vacio")
    return DatasetSplit(
        train_df=ordered.iloc[:split_point].copy(deep=False),
        test_df=ordered.iloc[split_point:].copy(deep=False),
    )


def apply_row_filter(df: pd.DataFrame, row_filter: str) -> pd.DataFrame:
    if row_filter in {"all", "none"}:
        return df.copy(deep=False)
    if row_filter == "current_ok_only":
        if CURRENT_ALERT_COLUMN not in df.columns:
            raise ValueError(f"Falta la columna requerida: {CURRENT_ALERT_COLUMN}")
        return df[df[CURRENT_ALERT_COLUMN].eq(0)].copy()
    raise ValueError("row_filter soportado: 'all' o 'current_ok_only'")


def build_training_matrix(
    train_df: pd.DataFrame,
    *,
    train_filter: str,
    extra_drop_columns: list[str] | None = None,
) -> TrainingMatrix:
    filtered = apply_row_filter(train_df, train_filter)
    if filtered.empty:
        raise ValueError(f"No quedan filas tras aplicar train_filter={train_filter!r}")
    if TARGET_COLUMN not in filtered.columns:
        raise ValueError(f"Falta la columna target: {TARGET_COLUMN}")

    drop_columns = list(DEFAULT_NON_FEATURE_COLUMNS)
    drop_columns.extend(extra_drop_columns or [])
    X = filtered.drop(columns=drop_columns, errors="ignore")
    y = filtered[TARGET_COLUMN].astype("int8")
    return TrainingMatrix(
        X=X,
        y=y,
        feature_columns=X.columns.tolist(),
        rows_after_filter=len(filtered),
    )


def select_feature_frame(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    missing = [column for column in feature_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas de features: {missing[:10]}")
    return df[feature_columns].copy()
