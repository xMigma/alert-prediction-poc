from __future__ import annotations

import pandas as pd

from alertas_tfg.evaluation import evaluate_predictions_by_group, sweep_prediction_thresholds


def test_evaluate_predictions_by_group_returns_metrics_per_client() -> None:
    predictions = pd.DataFrame(
        {
            "Client": ["Cliente_A", "Cliente_A", "Cliente_B", "Cliente_B"],
            "is_alerta_actual": [0, 0, 0, 0],
            "target_future_30m": [0, 1, 0, 1],
            "p_alerta": [0.1, 0.8, 0.6, 0.7],
        }
    )

    metrics = evaluate_predictions_by_group(predictions, threshold=0.5, evaluation_filter="current_ok_only")

    assert set(metrics["Client"].astype(str)) == {"Cliente_A", "Cliente_B"}
    assert set(metrics["rows_eval"]) == {2}
    assert "f1" in metrics.columns


def test_evaluate_predictions_by_group_handles_single_client() -> None:
    predictions = pd.DataFrame(
        {
            "Client": ["Cliente_A", "Cliente_A"],
            "is_alerta_actual": [0, 0],
            "target_future_30m": [0, 1],
            "p_alerta": [0.1, 0.8],
        }
    )

    metrics = evaluate_predictions_by_group(predictions, threshold=0.5, evaluation_filter="current_ok_only")

    assert list(metrics["Client"].astype(str)) == ["Cliente_A"]
    assert metrics.loc[0, "rows_eval"] == 2


def test_sweep_prediction_thresholds_evaluates_without_retraining() -> None:
    predictions = pd.DataFrame(
        {
            "is_alerta_actual": [0, 0, 0, 0],
            "target_future_30m": [0, 1, 0, 1],
            "p_alerta": [0.1, 0.8, 0.4, 0.7],
        }
    )

    results = sweep_prediction_thresholds(
        predictions,
        thresholds=[0.3, 0.5],
        evaluation_filter="current_ok_only",
    )

    assert list(results["threshold"]) == [0.3, 0.5]
    assert set(["precision", "recall", "f1"]).issubset(results.columns)
