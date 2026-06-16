from __future__ import annotations

from pathlib import Path

from alertas_tfg.demo_data import DEMO_CLIENTS, RAW_HEADER, generate_demo_data
from alertas_tfg.preprocessing.config import PreprocessingConfig
from alertas_tfg.preprocessing.io import clean_alerts_csv
from alertas_tfg.preprocessing.supervised import build_preprocessed_alerts


def test_generate_demo_data_is_deterministic_and_uses_public_schema(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"

    first = generate_demo_data(first_root, clients=("Cliente_A",), periods=24, hosts_per_client=2)
    second = generate_demo_data(second_root, clients=("Cliente_A",), periods=24, hosts_per_client=2)

    assert first[0].read_bytes() == second[0].read_bytes()
    raw = clean_alerts_csv(first[0])
    assert tuple(column for column in raw.columns if column != "timestamp") == RAW_HEADER
    assert set(raw["Host"].astype(str)) == {"demo-host-01-01", "demo-host-01-02"}
    assert set(raw["Status"].astype(str)).issubset({"OK", "CRITICAL"})


def test_demo_data_runs_through_preprocessing(tmp_path: Path) -> None:
    generate_demo_data(tmp_path, clients=("Cliente_A",), periods=48, hosts_per_client=1)

    dataset = build_preprocessed_alerts(
        config=PreprocessingConfig(client="Cliente_A", data_root=tmp_path, windows={"1H": 12})
    )

    assert not dataset.empty
    assert {"timestamp", "Host", "Service", "is_alerta_actual", "target_future_30m"}.issubset(dataset.columns)
    assert set(dataset["Host"].astype(str)) == {"demo-host-01-01"}


def test_default_demo_clients_are_fictitious() -> None:
    assert DEMO_CLIENTS == ("Cliente_A", "Cliente_B", "Cliente_C")
