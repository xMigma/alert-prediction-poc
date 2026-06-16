from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from alertas_tfg.features import build_training_matrix, load_dataset, read_dataset


def test_load_dataset_accepts_latest_pointer(tmp_path: Path) -> None:
    dataset_path = tmp_path / "runs" / "20260101_000000" / "dataset.csv"
    dataset_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00:00"],
            "Host": ["host-a"],
            "target_future_30m": [0],
        }
    ).to_csv(dataset_path, index=False)
    latest_path = tmp_path / "latest.txt"
    latest_path.write_text(f"{dataset_path.as_posix()}\n", encoding="utf-8")

    df = load_dataset(latest_path)

    assert list(df["Host"].astype(str)) == ["host-a"]
    assert pd.Timestamp("2026-01-01 00:00:00") == df.loc[0, "timestamp"]


def test_build_training_matrix_keeps_client_as_feature() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=4, freq="5min"),
            "Client": ["Cliente_A", "Cliente_B", "Cliente_C", "Cliente_B"],
            "Host": ["h1", "h2", "h3", "h4"],
            "Service": ["Ping"] * 4,
            "is_alerta_actual": [0, 0, 0, 0],
            "time_sin": [0.1, 0.2, 0.3, 0.4],
            "target_future_30m": [0, 1, 0, 1],
        }
    )

    matrix = build_training_matrix(df, train_filter="all")

    assert "Client" in matrix.feature_columns
    assert "target_future_30m" not in matrix.feature_columns
    assert "timestamp" not in matrix.feature_columns


def test_read_dataset_loads_csv_and_parquet_equivalently_with_max_rows(tmp_path: Path) -> None:
    source = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=4, freq="5min"), "Host": ["a", "b", "c", "d"], "is_alerta_actual": [0, 1, 0, 0], "value": [1.0, 2.0, 3.0, 4.0], "target_future_30m": [0, 1, 0, 1]})
    csv_path = tmp_path / "dataset.csv"
    parquet_path = tmp_path / "dataset.parquet"
    source.to_csv(csv_path, index=False)
    source.to_parquet(parquet_path, index=False)

    csv = load_dataset(csv_path, max_rows=2)
    parquet = load_dataset(parquet_path, max_rows=2)

    pd.testing.assert_frame_equal(csv, parquet, check_dtype=True)
    assert csv["Host"].astype(str).tolist() == ["c", "d"]


def test_read_dataset_rejects_unsupported_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Formato de dataset no soportado"):
        read_dataset(tmp_path / "dataset.json")


def test_load_dataset_accepts_parquet_latest_pointer(tmp_path: Path) -> None:
    dataset_path = tmp_path / "runs" / "run" / "dataset.parquet"
    dataset_path.parent.mkdir(parents=True)
    pd.DataFrame({"timestamp": [pd.Timestamp("2026-01-01")], "Host": ["host-parquet"], "target_future_30m": [0]}).to_parquet(dataset_path, index=False)
    latest_path = tmp_path / "latest.txt"
    latest_path.write_text(f"{dataset_path.as_posix()}\n", encoding="utf-8")

    df = load_dataset(latest_path)

    assert df["Host"].astype(str).tolist() == ["host-parquet"]
