from __future__ import annotations

import logging
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


def log_shap_artifacts_to_mlflow(*, run_dir: Path, run_name: str, shap_dir: Path, config: dict[str, Any]) -> None:
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        logger.warning("MLflow no esta instalado; los artefactos SHAP quedan solo en local")
        return

    tracking_uri = str((config.get("tracking") or {}).get("tracking_uri") or "sqlite:///outputs/tfg/mlflow.db")
    experiment_name = str((config.get("tracking") or {}).get("experiment_name") or "alertas_tfg")
    tracking_uris = [tracking_uri]
    if tracking_uri != "sqlite:///outputs/tfg/mlflow.db" and Path("outputs/tfg/mlflow.db").exists():
        tracking_uris.append("sqlite:///outputs/tfg/mlflow.db")

    for candidate_uri in tracking_uris:
        try:
            mlflow.set_tracking_uri(candidate_uri)
            client = MlflowClient(tracking_uri=candidate_uri)
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                logger.info("No se encontro el experimento MLflow %s en %s", experiment_name, candidate_uri)
                continue

            escaped_run_dir = str(run_dir).replace("'", "\\'")
            escaped_run_name = run_name.replace("'", "\\'")
            runs = client.search_runs(
                [experiment.experiment_id],
                filter_string=f"tags.local_run_dir = '{escaped_run_dir}'",
                max_results=1,
            ) or client.search_runs(
                [experiment.experiment_id],
                filter_string=f"tags.run_name = '{escaped_run_name}'",
                max_results=1,
            )
            if not runs:
                logger.info("No se encontro run MLflow para %s en %s", run_name, candidate_uri)
                continue

            mlflow.set_experiment(experiment_name)
            with mlflow.start_run(run_id=runs[0].info.run_id):
                mlflow.log_artifacts(str(shap_dir), artifact_path="shap")
            logger.info(
                "Artefactos SHAP registrados en MLflow tracking_uri=%s run_id=%s",
                candidate_uri,
                runs[0].info.run_id,
            )
            return
        except Exception as exc:
            logger.warning("No se pudieron registrar artefactos SHAP en MLflow tracking_uri=%s: %s", candidate_uri, exc)

    logger.warning("No se encontro ningun run MLflow para %s; SHAP queda solo en local", run_name)
