from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_WINDOWS: dict[str, int] = {
    "1H": 12,
    "1D": 288,
    "3D": 864,
    "1W": 2016,
}
DEFAULT_ALERT_STATUSES = ("WARNING", "CRITICAL", "UNKNOWN", "ALERTA")
RAW_COLUMNS_TO_DROP = (
    "Contact",
    "Cmd",
    "Address",
    "Type",
    "Retry",
    "Day",
    "Time",
    "Output",
    "source_file",
)


@dataclass(frozen=True)
class PreprocessingConfig:
    client: str = "Cliente_A"
    data_root: Path = Path("data/clients")
    frequency: str = "5min"
    horizon_steps: int = 6
    windows: Mapping[str, int] = field(default_factory=lambda: DEFAULT_WINDOWS.copy())
    alert_statuses: tuple[str, ...] = DEFAULT_ALERT_STATUSES
    output_filename: str = "dataset.csv"
    raw_pattern: str = "*.csv"

    @property
    def client_dir(self) -> Path:
        return self.data_root / self.client

    @property
    def raw_dir(self) -> Path:
        return self.client_dir / "raw"

    @property
    def output_dir(self) -> Path:
        return self.client_dir / "processed"

    @property
    def output_runs_dir(self) -> Path:
        return self.output_dir / "runs"

    @property
    def latest_path(self) -> Path:
        return self.output_dir / "latest.txt"
