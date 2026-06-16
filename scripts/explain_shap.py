from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys


TFG_ROOT = Path(__file__).resolve().parents[1]
if str(TFG_ROOT) not in sys.path:
    sys.path.insert(0, str(TFG_ROOT))

from alertas_tfg.explainability import explain_run_with_shap  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera explicabilidad SHAP para un run ya entrenado.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directorio local del run en outputs/runs.")
    parser.add_argument("--sample-size", type=int, default=2000, help="Numero maximo de filas a explicar.")
    parser.add_argument("--background-size", type=int, default=500, help="Numero maximo de filas de background.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-mlflow", action="store_true", help="No intenta registrar los artefactos en MLflow.")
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
    summary = explain_run_with_shap(
        run_dir=args.run_dir,
        sample_size=args.sample_size,
        background_size=args.background_size,
        random_state=args.random_state,
        log_to_mlflow=not args.no_mlflow,
    )
    print(
        "Explicacion SHAP completada: "
        f"run={summary.run_name} "
        f"explainer={summary.explainer_type} "
        f"rows_explained={summary.rows_explained} "
        f"rows_background={summary.rows_background} "
        f"shap_dir={summary.shap_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
