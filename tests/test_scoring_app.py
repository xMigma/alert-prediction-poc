from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from apps.streamlit.scoring import (
    add_prediction_result,
    apply_threshold_view,
    build_timeline,
    build_timeline_figure,
    discover_model_runs,
    filter_for_metrics,
    recompute_threshold_metrics,
)


class AlertScoringDemoTests(unittest.TestCase):
    def _write_run(
        self,
        root: Path,
        name: str,
        *,
        client: str = "Cliente_A",
        model_name: str = "lightgbm",
        complete: bool = True,
    ) -> Path:
        run_dir = root / name
        run_dir.mkdir(parents=True)
        manifest = {
            "run_name": name,
            "client": client,
            "model_name": model_name,
            "threshold": 0.35,
            "metrics": {
                "precision": 0.8,
                "recall": 0.5,
                "f1": 0.62,
                "average_precision": 0.7,
                "rows_eval": 10,
                "evaluation_filter": "current_ok_only",
            },
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if complete:
            (run_dir / "model.joblib").write_bytes(b"placeholder")
            pd.DataFrame({"p_alerta": [0.1, 0.9]}).to_csv(run_dir / "predictions.csv", index=False)
        return run_dir

    def test_discover_model_runs_ignores_incomplete_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_run(root, "complete")
            self._write_run(root, "incomplete", complete=False)

            runs = discover_model_runs(root)

        self.assertEqual([run.run_name for run in runs], ["complete"])
        self.assertEqual(runs[0].client, "Cliente_A")
        self.assertEqual(runs[0].model_name, "lightgbm")

    def test_apply_threshold_view_recomputes_predictions_and_risk(self) -> None:
        scored = apply_threshold_view(pd.DataFrame({"p_alerta": [0.2, 0.7, 0.95]}), 0.8)

        self.assertEqual(scored["y_pred"].tolist(), [0, 0, 1])
        self.assertEqual(scored["risk_band"].tolist(), ["Baja", "Media", "Alta"])

    def test_recompute_threshold_metrics_respects_current_ok_filter(self) -> None:
        scored = pd.DataFrame(
            {
                "target_future_30m": [1, 0, 1, 0],
                "y_pred": [1, 1, 0, 1],
                "is_alerta_actual": [0, 0, 0, 1],
            }
        )

        metrics = recompute_threshold_metrics(scored, "current_ok_only")

        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertEqual(metrics["rows_eval"], 3)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)


    def test_prediction_result_classifies_confusion_matrix_cases(self) -> None:
        scored = pd.DataFrame(
            {
                "y_pred": [1, 1, 0, 0],
                "target_future_30m": [1, 0, 1, 0],
            }
        )

        result = add_prediction_result(scored)

        self.assertEqual(
            result["prediction_result"].tolist(),
            ["Acierto", "Falso positivo", "No detectada", "Correcto sin alerta"],
        )

    def test_filter_for_metrics_removes_current_alert_rows_before_plotting(self) -> None:
        scored = pd.DataFrame(
            {
                "is_alerta_actual": [0, 1, 0],
                "p_alerta": [0.1, 0.9, 0.2],
            }
        )

        filtered = filter_for_metrics(scored, "current_ok_only")

        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered["is_alerta_actual"].sum(), 0)

    def test_build_timeline_keeps_one_row_per_service_timestamp_without_aggregates(self) -> None:
        scored = add_prediction_result(
            pd.DataFrame(
                {
                    "timestamp": pd.date_range("2026-01-01", periods=2, freq="5min"),
                    "p_alerta": [0.2, 0.8],
                    "y_pred": [0, 1],
                    "target_future_30m": [0, 1],
                }
            )
        )

        timeline = build_timeline(scored)

        self.assertEqual(len(timeline), 2)
        self.assertIn("p_alerta", timeline.columns)
        self.assertNotIn("riesgo_medio", timeline.columns)
        self.assertNotIn("riesgo_max", timeline.columns)

    def test_old_aggregate_risk_labels_are_not_in_app_source(self) -> None:
        source = Path("apps/streamlit/scoring.py").read_text(encoding="utf-8")

        self.assertNotIn("riesgo medio", source.lower())
        self.assertNotIn("riesgo máximo", source.lower())
        self.assertNotIn("riesgo max", source.lower())


    def test_timeline_figure_uses_valid_dark_plotly_layout(self) -> None:
        scored = add_prediction_result(
            pd.DataFrame(
                {
                    "timestamp": pd.date_range("2026-01-01", periods=2, freq="5min"),
                    "p_alerta": [0.2, 0.8],
                    "y_pred": [0, 1],
                    "target_future_30m": [0, 1],
                }
            )
        )

        fig = build_timeline_figure(build_timeline(scored), 0.5)
        encoded = fig.to_plotly_json()

        self.assertEqual(encoded["layout"]["paper_bgcolor"], "#0B1020")
        self.assertEqual(encoded["layout"]["plot_bgcolor"], "#0B1020")
        self.assertEqual(encoded["layout"]["yaxis"]["title"]["font"]["color"], "#E5E7EB")



if __name__ == "__main__":
    unittest.main()
