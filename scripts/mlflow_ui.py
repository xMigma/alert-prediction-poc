from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKEND_STORE_URI = f"sqlite:///{REPO_ROOT / 'outputs/tfg/mlflow.db'}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Abre la UI local de MLflow para el TFG.")
    parser.add_argument("--backend-store-uri", default=DEFAULT_BACKEND_STORE_URI)
    parser.add_argument("--port", type=int, default=5000)
    return parser.parse_args()


def ensure_backend_parent(backend_store_uri: str) -> None:
    if not backend_store_uri.startswith("sqlite:///"):
        return
    db_path = Path(backend_store_uri.removeprefix("sqlite:///"))
    db_path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    ensure_backend_parent(args.backend_store_uri)
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        args.backend_store_uri,
        "--port",
        str(args.port),
    ]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
