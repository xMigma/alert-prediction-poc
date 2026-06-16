from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from alertas_tfg.preprocessing.config import PreprocessingConfig
from alertas_tfg.preprocessing.events import prepare_raw_alert_events, prepare_raw_events
from alertas_tfg.preprocessing.io import (
    clean_alerts_csv,
    read_alert_events_csv,
    save_preprocessed_alerts,
    write_parquet_dataset_from_csv,
)
from alertas_tfg.preprocessing.supervised import add_future_target, build_supervised_dataset_from_raw
from alertas_tfg.preprocessing.unified import (
    build_unified_preprocessed_alerts,
    save_unified_preprocessed_alerts,
    save_unified_preprocessed_alerts_from_latest,
)


def test_clean_alerts_csv_skips_report_preamble(tmp_path: Path) -> None:
    raw_path = tmp_path / "events.csv"
    raw_path.write_text(
        "\n".join(
            [
                "Informe Centreon",
                "otra linea",
                "Day;Time;Host;Address;Service;Status;Type;Retry;Output;Contact;Cmd",
                "2026/01/01;00:00:00;host-a;10.0.0.1;Ping;OK;HARD;1;OK;;",
            ]
        ),
        encoding="utf-8",
    )

    df = clean_alerts_csv(raw_path)

    assert list(df["Host"]) == ["host-a"]
    assert pd.Timestamp("2026-01-01 00:00:00") == df.loc[0, "timestamp"]


def test_read_alert_events_csv_raw_builds_timestamp(tmp_path: Path) -> None:
    raw_path = tmp_path / "events.csv"
    raw_path.write_text(
        "\n".join(
            [
                "Informe Centreon",
                "Day;Time;Host;Address;Service;Status;Type;Retry;Output;Contact;Cmd",
                "2026/01/01;00:00:00;host-a;10.0.0.1;Ping;WARNING;HARD;1;WARN;;",
            ]
        ),
        encoding="utf-8",
    )

    df = read_alert_events_csv(raw_path)

    assert pd.Timestamp("2026-01-01 00:00:00") == df.loc[0, "timestamp"]


def test_prepare_raw_events_characterizes_cleanup_ordering_and_duplicate_resolution() -> None:
    raw = pd.DataFrame(
        {
            "Day": ["2026/01/01", "2026/01/01", "2026/01/01", "bad", "2026/01/01"],
            "Time": ["00:05:00", "00:00:00", "00:00:00", "time", "00:10:00"],
            " host ": [2, 1, 1, 1, None],
            " SERVICE ": [9, "Ping", "Ping", "Disk", "Ping"],
            " status ": [" warning ", "OK", " critical ", "OK", "WARNING"],
            "Address": ["a", "b", "c", "d", "e"],
            "Client": ["client-a"] * 5,
        }
    )

    events = prepare_raw_events(raw)

    assert events[["Host", "Service"]].to_dict("records") == [
        {"Host": "1.0", "Service": "Ping"},
        {"Host": "2.0", "Service": "9"},
    ]
    assert events["timestamp"].tolist() == [
        pd.Timestamp("2026-01-01 00:00:00"),
        pd.Timestamp("2026-01-01 00:05:00"),
    ]
    assert events["Status"].tolist() == [" critical ", " warning "]
    assert {"Address", "Day", "Time"}.isdisjoint(events.columns)
    assert events["Client"].tolist() == ["client-a", "client-a"]


def test_prepare_raw_alert_events_normalizes_statuses_after_cleanup() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01 00:05:00",
                "2026-01-01 00:00:00",
                "2026-01-01 00:10:00",
                "invalid",
            ],
            "Host": ["h1", "h1", "h1", "h1"],
            "Service": ["Ping", "Ping", "Disk", "Disk"],
            "Status": [" ok ", " critical ", None, "WARNING"],
        }
    )

    events = prepare_raw_alert_events(raw)

    assert events[["timestamp", "Host", "Service", "alerta"]].to_dict("records") == [
        {
            "timestamp": pd.Timestamp("2026-01-01 00:00:00"),
            "Host": "h1",
            "Service": "Ping",
            "alerta": 1,
        },
        {
            "timestamp": pd.Timestamp("2026-01-01 00:05:00"),
            "Host": "h1",
            "Service": "Ping",
            "alerta": 0,
        },
    ]


def test_prepare_raw_events_requires_status_not_status_code() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00:00"],
            "Host": ["h1"],
            "Service": ["Ping"],
            "status_code": ["CRITICAL"],
        }
    )

    with pytest.raises(ValueError, match=r"Faltan columnas raw obligatorias: \['Status'\]"):
        prepare_raw_events(raw)


def test_build_supervised_dataset_from_raw_characterizes_raw_normalization() -> None:
    raw = pd.DataFrame(
        {
            " timestamp ": [
                "2026-01-01 00:05:00",
                "2026-01-01 00:00:00",
                "2026-01-01 00:00:00",
                "2026-01-01 00:10:00",
                "2026-01-01 00:00:00",
                "2026-01-01 00:05:00",
                "invalid",
            ],
            " host ": ["h1"] * 7,
            " service ": ["Ping", "Ping", "Ping", "Ping", "ping", "ping", "Disk"],
            " status ": [" ok ", "OK", " critical ", "UNKNOWN", "WARNING", "OK", "CRITICAL"],
            "Address": ["10.0.0.1"] * 7,
            "Client": ["client-a"] * 7,
        }
    )

    dataset = build_supervised_dataset_from_raw(
        raw,
        PreprocessingConfig(frequency="5min", horizon_steps=1, windows={}),
    )

    assert dataset["timestamp"].tolist() == sorted(dataset["timestamp"].tolist())
    assert set(dataset["Service"].astype(str)) == {"Ping", "ping"}
    actual = {
        (row.timestamp, str(row.Service), row.is_alerta_actual, row.target_future_30m)
        for row in dataset.itertuples()
    }
    assert {
        (pd.Timestamp("2026-01-01 00:00:00"), "Ping", 1, 0),
        (pd.Timestamp("2026-01-01 00:05:00"), "Ping", 0, 1),
        (pd.Timestamp("2026-01-01 00:00:00"), "ping", 1, 0),
    }.issubset(actual)
    assert {"Status", "Address", "Client"}.isdisjoint(dataset.columns)

def test_add_future_target_marks_alert_within_next_30_minutes() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=8, freq="5min"),
            "Host": ["h1"] * 8,
            "Service": ["s1"] * 8,
            "is_alerta_actual": [0, 0, 0, 1, 0, 0, 0, 0],
        }
    )

    out = add_future_target(df, horizon_steps=3)

    assert out.loc[0, "target_future_30m"] == 1
    assert out.loc[1, "target_future_30m"] == 1
    assert out.loc[2, "target_future_30m"] == 1


def test_save_preprocessed_alerts_writes_versioned_runs(tmp_path: Path) -> None:
    config = PreprocessingConfig(client="client-a", data_root=tmp_path)
    df = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-01-01 00:00:00")],
            "Host": ["host-a"],
            "Service": ["Ping"],
            "target_future_30m": [0],
        }
    )

    first_path = save_preprocessed_alerts(df, config)
    second_path = save_preprocessed_alerts(df, config)

    assert first_path.exists()
    assert second_path.exists()
    assert first_path != second_path
    assert first_path.parent.parent == config.output_runs_dir
    assert not (config.output_dir / config.output_filename).exists()
    assert config.latest_path.read_text(encoding="utf-8").strip() == second_path.with_suffix(".parquet").resolve().as_posix()
    assert first_path.with_suffix(".parquet").exists()
    assert second_path.with_suffix(".parquet").exists()
    pd.testing.assert_frame_equal(pd.read_csv(second_path, parse_dates=["timestamp"]), pd.read_parquet(second_path.with_suffix(".parquet")), check_dtype=False)
    metadata = pd.read_json(second_path.with_name("metadata.json"), typ="series")
    assert metadata["dataset_path"] == second_path.as_posix()
    assert metadata["parquet_dataset_path"] == second_path.with_suffix(".parquet").as_posix()


def test_build_and_save_unified_preprocessed_alerts_from_latest_pointers(tmp_path: Path) -> None:
    clients = ["Cliente_A", "Cliente_B", "Cliente_C"]
    for index, client in enumerate(clients):
        processed_dir = tmp_path / client / "processed"
        dataset_path = processed_dir / "runs" / "20260101" / "dataset.csv"
        dataset_path.parent.mkdir(parents=True)
        pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-01-01 00:00:00") + pd.Timedelta(minutes=5 * (2 - index))],
                "Host": [f"host-{client}"],
                "Service": ["Ping"],
                "is_alerta_actual": [0],
                "target_future_30m": [index % 2],
            }
        ).to_csv(dataset_path, index=False)
        parquet_path = dataset_path.with_suffix(".parquet")
        pd.read_csv(dataset_path).to_parquet(parquet_path, index=False)
        latest_target = dataset_path if index == 0 else parquet_path
        (processed_dir / "latest.txt").write_text(f"{latest_target.as_posix()}\n", encoding="utf-8")

    unified = build_unified_preprocessed_alerts(clients, data_root=tmp_path)
    output_path = save_unified_preprocessed_alerts(unified, clients=clients, data_root=tmp_path)

    assert list(unified["Client"].astype(str).sort_values()) == sorted(clients)
    assert list(unified["timestamp"]) == sorted(unified["timestamp"])
    assert {"Host", "Service", "Client", "target_future_30m"}.issubset(unified.columns)
    assert output_path.exists()
    assert (output_path.parent / "metadata.json").exists()
    assert output_path.with_suffix(".parquet").exists()
    parquet = pd.read_parquet(output_path.with_suffix(".parquet"))
    for column in parquet.select_dtypes(include=["category"]).columns:
        parquet[column] = parquet[column].astype("object")
    pd.testing.assert_frame_equal(pd.read_csv(output_path, parse_dates=["timestamp"]), parquet, check_dtype=False)
    assert (tmp_path / "_unified" / "processed" / "latest.txt").read_text(encoding="utf-8").strip() == output_path.with_suffix(".parquet").resolve().as_posix()


def test_save_unified_preprocessed_alerts_from_latest_writes_streaming_parquet(tmp_path: Path) -> None:
    clients = ["A", "B"]
    for index, client in enumerate(clients):
        processed_dir = tmp_path / client / "processed"
        dataset_path = processed_dir / "runs" / "run" / "dataset.csv"
        dataset_path.parent.mkdir(parents=True)
        pd.DataFrame({"timestamp": [f"2026-01-01 00:0{index}:00"], "Host": [client], "Service": ["Ping"], "is_alerta_actual": [0], "target_future_30m": [index]}).to_csv(dataset_path, index=False)
        parquet_path = dataset_path.with_suffix(".parquet")
        pd.read_csv(dataset_path).to_parquet(parquet_path, index=False)
        (processed_dir / "latest.txt").write_text(f"{parquet_path.as_posix()}\n", encoding="utf-8")

    output_path = save_unified_preprocessed_alerts_from_latest(clients, data_root=tmp_path)

    parquet_path = output_path.with_suffix(".parquet")
    assert parquet_path.exists()
    pd.testing.assert_frame_equal(pd.read_csv(output_path), pd.read_parquet(parquet_path), check_dtype=False)
    metadata = pd.read_json(output_path.with_name("metadata.json"), typ="series")
    assert metadata["dataset_path"] == output_path.as_posix()
    assert metadata["parquet_dataset_path"] == parquet_path.as_posix()
    assert (tmp_path / "_unified" / "processed" / "latest.txt").read_text(encoding="utf-8").strip() == output_path.with_suffix(".parquet").resolve().as_posix()


def test_streaming_unified_requires_csv_sibling_for_parquet_latest(tmp_path: Path) -> None:
    processed_dir = tmp_path / "A" / "processed"
    parquet_path = processed_dir / "runs" / "run" / "dataset.parquet"
    parquet_path.parent.mkdir(parents=True)
    pd.DataFrame({"timestamp": ["2026-01-01 00:00:00"], "Host": ["A"]}).to_parquet(parquet_path, index=False)
    (processed_dir / "latest.txt").write_text(f"{parquet_path.as_posix()}\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="CSV hermano requerido para unificar"):
        save_unified_preprocessed_alerts_from_latest(["A"], data_root=tmp_path)


def test_write_parquet_dataset_from_csv_preserves_schema_across_chunks(tmp_path: Path) -> None:
    csv_path = tmp_path / "dataset.csv"
    expected = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=5, freq="5min"), "Host": ["a", "b", "c", "d", "e"], "value": [1, 2, 3, 4, 5]})
    expected.to_csv(csv_path, index=False)

    parquet_path = write_parquet_dataset_from_csv(csv_path, chunksize=2)

    pd.testing.assert_frame_equal(pd.read_csv(csv_path), pd.read_parquet(parquet_path), check_dtype=False)
