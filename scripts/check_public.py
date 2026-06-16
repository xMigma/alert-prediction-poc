#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_CLIENTS = {"Cliente_A", "Cliente_B", "Cliente_C", "_unified"}
GENERATED_SUFFIXES = {".csv", ".parquet", ".joblib", ".db", ".sqlite"}
SKIP_TEXT_SCAN = {Path("scripts/check_public.py")}
ALLOWED_GENERATED_FILES = {
    Path("data/clients/Cliente_A/raw/demo_events.csv"),
    Path("data/clients/Cliente_B/raw/demo_events.csv"),
    Path("data/clients/Cliente_C/raw/demo_events.csv"),
    Path("data/clients/Cliente_A/causal/demo_artifact.joblib"),
    Path("outputs/runs/Cliente_A-lightgbm-20260612T101344Z/confusion_matrix.csv"),
    Path("outputs/runs/Cliente_A-lightgbm-20260612T101344Z/metrics.json"),
    Path("outputs/runs/Cliente_A-lightgbm-20260612T101344Z/model.joblib"),
    Path("outputs/runs/Cliente_A-lightgbm-20260612T101344Z/predictions.csv"),
}


def tracked_files() -> list[Path]:
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
    return [Path(path) for path in result.stdout.decode().split("\0") if path]


def audit_public_tree() -> list[str]:
    errors: list[str] = []
    for relative in tracked_files():
        path = ROOT / relative
        if not path.exists():
            continue
        if relative.suffix.lower() in GENERATED_SUFFIXES and relative not in ALLOWED_GENERATED_FILES:
            errors.append(f"Artefacto generado versionado: {relative}")

        parts = relative.parts
        if len(parts) >= 3 and parts[:2] == ("data", "clients") and parts[2] not in ALLOWED_CLIENTS:
            errors.append(f"Directorio de cliente no permitido: {relative}")

        if relative.suffix == ".ipynb":
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook.get("cells", [])):
                if cell.get("execution_count") is not None or cell.get("outputs"):
                    errors.append(f"Notebook ejecutado: {relative}, celda {index}")

        if relative in SKIP_TEXT_SCAN or not _is_text(path):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"(?:^|[\s\"'])/home/", text):
            errors.append(f"Ruta local absoluta: {relative}")
        if "-----BEGIN PRIVATE KEY-----" in text:
            errors.append(f"Clave privada: {relative}")
        if re.search(r"(?i)(api[_-]?key|password|secret|token)\s*[:=]\s*[\"'][^<\s][^\"']+", text):
            errors.append(f"Posible secreto: {relative}")
    return errors


def _is_text(path: Path) -> bool:
    return path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".pdf"}


def main() -> int:
    errors = audit_public_tree()
    if errors:
        print("\n".join(errors))
        return 1
    print("Auditoria publica correcta")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
