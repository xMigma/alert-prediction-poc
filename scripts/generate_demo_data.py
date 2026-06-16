#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


TFG_ROOT = Path(__file__).resolve().parents[1]
if str(TFG_ROOT) not in sys.path:
    sys.path.insert(0, str(TFG_ROOT))

from alertas_tfg.demo_data import DEMO_CLIENTS, generate_demo_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera CSV raw sinteticos para la demo publica.")
    parser.add_argument("--clients", nargs="+", default=list(DEMO_CLIENTS))
    parser.add_argument("--data-root", type=Path, default=Path("data/clients"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--periods", type=int, default=7 * 24 * 12)
    parser.add_argument("--hosts-per-client", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = generate_demo_data(
        args.data_root,
        clients=tuple(args.clients),
        seed=args.seed,
        periods=args.periods,
        hosts_per_client=args.hosts_per_client,
    )
    for path in paths:
        print(f"Datos sinteticos guardados en {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
