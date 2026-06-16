from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys


TFG_ROOT = Path(__file__).resolve().parents[1]
if str(TFG_ROOT) not in sys.path:
    sys.path.insert(0, str(TFG_ROOT))

from alertas_tfg.preprocessing import (  # noqa: E402
    PreprocessingConfig,
    build_preprocessed_alerts,
    save_preprocessed_alerts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera el CSV preprocesado para el TFG.")
    parser.add_argument("--client", default="Cliente_A")
    parser.add_argument("--data-root", type=Path, default=Path("data/clients"))
    parser.add_argument("--frequency", default="5min")
    parser.add_argument("--horizon-steps", type=int, default=6)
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
    config = PreprocessingConfig(
        client=args.client,
        data_root=args.data_root,
        frequency=args.frequency,
        horizon_steps=args.horizon_steps,
    )
    df = build_preprocessed_alerts(config=config)
    output_path = save_preprocessed_alerts(df, config)
    print(f"Preprocesado guardado en {output_path} con shape={df.shape}")
    print(f"Puntero latest actualizado en {config.latest_path}")
    print(df["target_future_30m"].value_counts(dropna=False).sort_index().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
