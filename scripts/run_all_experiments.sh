#!/usr/bin/env bash
set -euo pipefail

CONFIG_DIR="${1:-configs}"
LOG_DIR="${2:-outputs/logs}"
RUN_PREFIX="${3:-}"

mkdir -p "${LOG_DIR}"

configs=(
  "${CONFIG_DIR}/historical_host_service.yml"
  "${CONFIG_DIR}/logistic_regression.yml"
  "${CONFIG_DIR}/hist_gradient_boosting.yml"
  "${CONFIG_DIR}/lightgbm.yml"
  "${CONFIG_DIR}/xgboost.yml"
  "${CONFIG_DIR}/catboost.yml"
  "${CONFIG_DIR}/random_forest.yml"
)

for config in "${configs[@]}"; do
  name="$(basename "${config}" .yml)"
  log_path="${LOG_DIR}/${name}.log"
  run_name_args=()
  if [[ -n "${RUN_PREFIX}" ]]; then
    run_name_args=(--run-name "${RUN_PREFIX}-${name}")
  fi
  echo "[$(date --iso-8601=seconds)] Starting ${config}"
  .venv/bin/python scripts/train.py --config "${config}" "${run_name_args[@]}" 2>&1 | tee "${log_path}"
  echo "[$(date --iso-8601=seconds)] Finished ${config}"
done
