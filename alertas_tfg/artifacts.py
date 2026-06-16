from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import pandas as pd
import yaml


def write_confusion_matrix_artifacts(
    csv_path: Path,
    json_path: Path,
    png_path: Path,
    metrics: dict[str, Any],
) -> None:
    matrix = metrics.get("confusion_matrix")
    labels = metrics.get("labels")
    if matrix is None or labels is None:
        return

    labels = [str(label) for label in labels]
    df = pd.DataFrame(matrix, index=[f"true_{label}" for label in labels], columns=[f"pred_{label}" for label in labels])
    df.to_csv(csv_path)
    write_json(
        json_path,
        {
            "labels": labels,
            "matrix": matrix,
            "rows": df.to_dict(orient="index"),
        },
    )
    write_confusion_matrix_png(png_path, matrix, labels)


def write_confusion_matrix_png(
    path: Path,
    matrix: list[list[int]],
    labels: list[str],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Matriz de confusion")
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_xticks(range(len(labels)), labels=[f"pred_{label}" for label in labels])
    ax.set_yticks(range(len(labels)), labels=[f"true_{label}" for label in labels])

    max_value = max(max(row) for row in matrix) if matrix else 0
    threshold = max_value / 2 if max_value else 0
    for row_idx, row in enumerate(matrix):
        for col_idx, value in enumerate(row):
            text_color = "white" if value > threshold else "black"
            ax.text(col_idx, row_idx, str(value), ha="center", va="center", color=text_color)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
