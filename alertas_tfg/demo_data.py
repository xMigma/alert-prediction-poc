from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


DEMO_CLIENTS = ("Cliente_A", "Cliente_B", "Cliente_C")
DEMO_SERVICES = ("CPU", "Disco", "API", "Base_de_datos")
RAW_HEADER = (
    "Day", "Time", "Host", "Address", "Service", "Status",
    "Type", "Retry", "Output", "Contact", "Cmd",
)


def generate_demo_data(
    data_root: Path = Path("data/clients"),
    *,
    clients: tuple[str, ...] = DEMO_CLIENTS,
    seed: int = 42,
    periods: int = 7 * 24 * 12,
    hosts_per_client: int = 3,
) -> list[Path]:
    """Genera CSV raw ficticios y reproducibles para ejecutar la PoC."""
    if periods < 2:
        raise ValueError("periods debe ser al menos 2")
    if hosts_per_client < 1:
        raise ValueError("hosts_per_client debe ser al menos 1")

    output_paths = []
    for client_index, client in enumerate(clients):
        rng = np.random.default_rng(seed + client_index)
        output_path = data_root / client / "raw" / "demo_events.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _write_client_events(
            output_path,
            rng=rng,
            client_index=client_index,
            periods=periods,
            hosts_per_client=hosts_per_client,
        )
        output_paths.append(output_path)
    return output_paths


def _write_client_events(
    output_path: Path,
    *,
    rng: np.random.Generator,
    client_index: int,
    periods: int,
    hosts_per_client: int,
) -> None:
    start = datetime(2026, 1, 1) + timedelta(days=client_index * 10)
    incident_remaining = np.zeros(hosts_per_client, dtype=int)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        file.write("Informe sintetico para demostracion publica\n")
        writer = csv.writer(file, delimiter=";", lineterminator="\n")
        writer.writerow(RAW_HEADER)

        for step in range(periods):
            timestamp = start + timedelta(minutes=5 * step)
            for host_index in range(hosts_per_client):
                if incident_remaining[host_index] == 0 and rng.random() < 0.012:
                    incident_remaining[host_index] = int(rng.integers(3, 10))
                incident_active = incident_remaining[host_index] > 0
                incident_remaining[host_index] = max(0, incident_remaining[host_index] - 1)

                for service_index, service in enumerate(DEMO_SERVICES):
                    periodic_peak = (step + host_index * 7 + service_index * 13) % 288 < 4
                    probability = 0.004 + service_index * 0.002
                    probability += 0.30 if incident_active and service in {"API", "Base_de_datos"} else 0.0
                    probability += 0.08 if periodic_peak and service in {"CPU", "Disco"} else 0.0
                    status = "CRITICAL" if rng.random() < probability else "OK"
                    host = f"demo-host-{client_index + 1:02d}-{host_index + 1:02d}"
                    writer.writerow(
                        (
                            timestamp.strftime("%Y/%m/%d"),
                            timestamp.strftime("%H:%M:%S"),
                            host,
                            "",
                            service,
                            status,
                            "HARD",
                            "1",
                            f"Estado sintetico {status}",
                            "",
                            "",
                        )
                    )
