from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
from typing import Any

import pandas as pd


def compare_runs(runs_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for manifest_path in sorted(runs_dir.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metrics = manifest.get("metrics", {})
        rows.append(
            {
                "run_name": manifest.get("run_name"),
                "client": manifest.get("client"),
                "experiment_name": manifest.get("experiment_name"),
                "model_name": manifest.get("model_name"),
                "params_hash": manifest.get("params_hash"),
                "params_summary": manifest.get("params_summary"),
                "train_filter": manifest.get("train_filter"),
                "evaluation_filter": manifest.get("evaluation_filter"),
                "max_rows": manifest.get("max_rows"),
                "split_ratio": manifest.get("split_ratio"),
                "rows_total": manifest.get("rows_total"),
                "rows_train_model": manifest.get("rows_train_model"),
                "rows_test": manifest.get("rows_test"),
                "feature_count": manifest.get("feature_count"),
                "search_enabled": manifest.get("search_enabled", False),
                "selection_metric": manifest.get("selection_metric"),
                "min_precision": manifest.get("min_precision"),
                "threshold": manifest.get("threshold"),
                "best_threshold": manifest.get("best_threshold"),
                "best_cv_metric": manifest.get("best_cv_metric"),
                "best_params": json.dumps(manifest.get("best_params", {}), sort_keys=True, default=str),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
                "average_precision": metrics.get("average_precision"),
                "run_dir": str(manifest_path.parent),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["f1", "recall"], ascending=False, na_position="last")


def infer_client_from_input_path(path: Path) -> str:
    parts = path.parts
    for index, part in enumerate(parts):
        if part == "clients" and index + 1 < len(parts):
            return parts[index + 1]
    return "unknown"


def build_run_name(client: str, model_name: str, *, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{safe_slug(client)}-{safe_slug(model_name)}-{stamp}"


def params_hash(params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def short_params_summary(params: dict[str, Any], *, max_length: int = 160) -> str:
    if not params:
        return "defaults"
    summary = ", ".join(f"{key}={value}" for key, value in sorted(params.items()))
    return summary if len(summary) <= max_length else f"{summary[: max_length - 3]}..."


def safe_slug(value: str) -> str:
    slug = "".join(character if character.isalnum() or character in {"-", "_"} else "-" for character in value)
    return slug.strip("-") or "unknown"
