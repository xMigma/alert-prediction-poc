from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys


TFG_ROOT = Path(__file__).resolve().parents[1]
if str(TFG_ROOT) not in sys.path:
    sys.path.insert(0, str(TFG_ROOT))

from alertas_tfg.preprocessing import save_unified_preprocessed_alerts_from_latest  # noqa: E402


DEFAULT_CLIENTS = ["Cliente_A", "Cliente_B", "Cliente_C"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera un CSV preprocesado unificado multi-cliente.")
    parser.add_argument("--clients", nargs="+", default=DEFAULT_CLIENTS)
    parser.add_argument("--data-root", type=Path, default=Path("data/clients"))
    parser.add_argument("--output-client", default="_unified")
    parser.add_argument("--output-filename", default="dataset.csv")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    output_path = save_unified_preprocessed_alerts_from_latest(
        args.clients,
        data_root=args.data_root,
        output_client=args.output_client,
        output_filename=args.output_filename,
    )
    latest_path = args.data_root / args.output_client / "processed" / "latest.txt"
    print(f"Dataset unificado guardado en {output_path}")
    print(f"Puntero latest actualizado en {latest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
