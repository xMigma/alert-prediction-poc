from __future__ import annotations

import argparse
from dataclasses import replace
import logging
from pathlib import Path

from alertas_tfg.config import DataConfig, ExperimentConfig, ModelConfig, config_from_yaml
from alertas_tfg.experiments import run_experiment
from alertas_tfg.models import available_model_names




def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena modelos del TFG con una interfaz canonica.")
    parser.add_argument("--config", type=Path, help="YAML de experimento.")
    parser.add_argument("--model", choices=available_model_names())
    parser.add_argument("--input-path", type=Path)
    parser.add_argument("--run-name", help="Sobrescribe run_name del YAML o identifica la ejecucion por argumentos.")
    args = parser.parse_args(argv)
    if args.config is None:
        missing = [name for name in ("model", "input_path") if getattr(args, name) is None]
        if missing:
            parser.error("--model y --input-path son obligatorios cuando no se usa --config")
    return args


def main() -> int:
    args = parse_args()
    configure_logging()
    if args.config is not None:
        return run_config_experiment(args)
    return run_general_experiment(args)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def run_config_experiment(args: argparse.Namespace) -> int:
    config = config_from_yaml(args.config)
    if args.run_name:
        config = replace(config, run_name=args.run_name)
    summary = run_experiment(enable_mlflow(config))
    print_experiment_summary(summary)
    return 0


def run_general_experiment(args: argparse.Namespace) -> int:
    config = build_general_experiment_config(args)
    summary = run_experiment(config)
    print_experiment_summary(summary)
    return 0


def print_experiment_summary(summary: object) -> None:
    print(
        "Experimento completado: "
        f"run={summary.run_name} "
        f"model={summary.model_name} "
        f"rows_total={summary.rows_total} "
        f"rows_train_model={summary.rows_train_model} "
        f"rows_test={summary.rows_test} "
        f"features={summary.feature_count} "
        f"f1={summary.metrics.get('f1')} "
        f"run_dir={summary.run_dir}"
    )


def build_general_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    base_config = load_model_base_config(args.model)
    config = replace(
        base_config,
        run_name=args.run_name,
        data=replace(base_config.data, input_path=args.input_path),
        model=replace(base_config.model, name=args.model),
    )
    return enable_mlflow(config)


def enable_mlflow(config: ExperimentConfig) -> ExperimentConfig:
    return replace(
        config,
        tracking=replace(
            config.tracking,
            enabled=True,
        ),
    )


def load_model_base_config(model_name: str) -> ExperimentConfig:
    config_path = Path("configs") / f"{model_name}.yml"
    if config_path.exists():
        return config_from_yaml(config_path)
    return ExperimentConfig(
        experiment_name=model_name,
        data=DataConfig(),
        model=ModelConfig(name=model_name),
    )

