#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
TFG_ROOT = REPO_ROOT
if str(TFG_ROOT) not in sys.path:
    sys.path.insert(0, str(TFG_ROOT))

from alertas_tfg.cooccurrence import (
    CooccurrenceConfig,
    build_cooccurrence_artifact_from_raw,
    save_cooccurrence_artifact,
)
from alertas_tfg.preprocessing.config import PreprocessingConfig
from alertas_tfg.preprocessing.io import load_raw_alerts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the lightweight Streamlit co-occurrence demo artifact.")
    parser.add_argument("--client", default="Cliente_A", help="Client/hostgroup folder under data/clients")
    parser.add_argument("--output", type=Path, default=None, help="Output .joblib path")
    parser.add_argument("--max-services", type=int, default=12)
    parser.add_argument("--min-alert-rate", type=float, default=0.002)
    parser.add_argument("--top-rows", type=int, default=120)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--min-group-delta", type=float, default=0.0)
    parser.add_argument("--min-group-jaccard", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client_root = TFG_ROOT / "data" / "clients" / args.client
    output = args.output or client_root / "causal" / "demo_artifact.joblib"

    config = CooccurrenceConfig(
        hostgroup=args.client,
        max_services=args.max_services,
        min_alert_rate=args.min_alert_rate,
        top_rows=args.top_rows,
        min_support=args.min_support,
        min_group_delta=args.min_group_delta,
        min_group_jaccard=args.min_group_jaccard,
    )
    raw_config = PreprocessingConfig(
        client=args.client,
        data_root=TFG_ROOT / "data" / "clients",
        frequency=config.frequency,
    )
    raw = load_raw_alerts(raw_config)
    artifact = build_cooccurrence_artifact_from_raw(
        raw,
        config,
        input_source=str(raw_config.raw_dir),
    )
    save_cooccurrence_artifact(artifact, output)

    print(f"Artefacto de co-ocurrencia guardado en: {output}")
    print(
        f"Servicios={artifact.metadata['services_selected']} | "
        f"pares={artifact.metadata['pairs']} | "
        f"grupos={artifact.metadata['groups']} | "
        f"buckets={artifact.metadata['rows_buckets']}"
    )


if __name__ == "__main__":
    main()
