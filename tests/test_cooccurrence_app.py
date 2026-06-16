from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import pandas as pd

from alertas_tfg.cooccurrence import build_cooccurrence_graph, executive_sentence
from apps.streamlit.cooccurrence import (
    build_bar_figure,
    build_graph_figure,
    build_group_bar_figure,
    build_group_kpis,
    build_kpis,
    filter_groups,
    filter_ranking,
    group_label,
    service_options,
)


def _ranking() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "service_a": ["svc_a", "svc_b", "svc_c"],
            "service_b": ["svc_b", "svc_c", "svc_d"],
            "service_a_label": ["A", "B", "C"],
            "service_b_label": ["B", "C", "D"],
            "p_a": [0.2, 0.1, 0.1],
            "p_b": [0.1, 0.2, 0.2],
            "p_b_given_a": [0.5, 0.4, 0.4],
            "p_a_given_b": [0.4, 0.2, 0.2],
            "delta_b_given_a": [0.4, 0.2, 0.2],
            "delta_a_given_b": [0.2, 0.1, 0.1],
            "delta_max": [0.4, 0.2, 0.2],
            "lift_b_given_a": [5.0, 2.0, 2.0],
            "lift_a_given_b": [2.0, 2.0, 2.0],
            "lift_max": [5.0, 2.0, 2.0],
            "jaccard": [0.25, 0.4, 0.4],
            "support_a": [10, 8, 8],
            "support_b": [5, 6, 6],
            "support_both": [4, 2, 2],
            "support_union": [11, 12, 12],
        }
    )


class CooccurrenceAppTests(unittest.TestCase):
    def test_filter_ranking_filters_service_support_top_n_and_sort_metric(self) -> None:
        artifact = SimpleNamespace(cooccurrence_ranking=_ranking())

        result = filter_ranking(artifact, service="A", min_support=3, top_n=5, sort_by="delta_max")

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["service_b_label"], "B")

    def test_service_options_collects_services_from_both_sides(self) -> None:
        artifact = SimpleNamespace(cooccurrence_ranking=_ranking())

        self.assertEqual(service_options(artifact), ["Todos", "A", "B", "C", "D"])


    def test_filter_groups_builds_connected_components_from_ranking(self) -> None:
        artifact = SimpleNamespace(cooccurrence_ranking=_ranking())

        groups = filter_groups(artifact, min_support=2, min_delta=0.2, min_jaccard=0.2)

        self.assertEqual(len(groups), 1)
        self.assertEqual(group_label(groups.iloc[0]), "Grupo 1 (4 servicios)")
        self.assertIn("A", groups.iloc[0]["services"])
        self.assertIn("D", groups.iloc[0]["services"])

    def test_build_group_kpis_reports_group_metrics(self) -> None:
        groups = filter_groups(_ranking(), min_support=2, min_delta=0.2, min_jaccard=0.2)

        kpis = build_group_kpis(groups)

        self.assertEqual(kpis["Grupos encontrados"], "1")
        self.assertEqual(kpis["Mayor grupo"], "4")
        self.assertEqual(kpis["Servicios agrupados"], "4")
        self.assertEqual(kpis["Coincidencias top"], "4")


    def test_graph_figure_uses_valid_dark_plotly_layout(self) -> None:
        graph = build_cooccurrence_graph(_ranking(), min_support=2, min_delta=0.2, min_jaccard=0.2)

        fig = build_graph_figure(graph)
        encoded = fig.to_plotly_json()

        self.assertEqual(encoded["layout"]["paper_bgcolor"], "#0B1020")
        self.assertEqual(encoded["layout"]["plot_bgcolor"], "#0B1020")
        self.assertGreaterEqual(len(encoded["data"]), 2)

    def test_group_bar_figure_uses_valid_dark_plotly_layout(self) -> None:
        groups = filter_groups(_ranking(), min_support=2, min_delta=0.2, min_jaccard=0.2)

        fig = build_group_bar_figure(groups)
        encoded = fig.to_plotly_json()

        self.assertEqual(encoded["layout"]["paper_bgcolor"], "#0B1020")
        self.assertEqual(encoded["layout"]["plot_bgcolor"], "#0B1020")
        self.assertEqual(encoded["data"][0]["orientation"], "h")

    def test_executive_sentence_mentions_cooccurrence_metrics(self) -> None:
        sentence = executive_sentence(_ranking().iloc[0])

        self.assertIn("Cuando A esta activa", sentence)
        self.assertIn("pasa de 10.0% a 50.0%", sentence)
        self.assertIn("lift 5.00x", sentence)
        self.assertIn("Jaccard=0.250", sentence)

    def test_build_kpis_reports_new_metrics(self) -> None:
        artifact = SimpleNamespace(metadata={"services_selected": 2}, service_map=pd.DataFrame())

        kpis = build_kpis(artifact, _ranking())

        self.assertEqual(kpis["Servicios analizados"], "2")
        self.assertEqual(kpis["Pares encontrados"], "3")
        self.assertEqual(kpis["Mayor delta"], "40.0 pp")
        self.assertEqual(kpis["Mayor Jaccard"], "0.400")
        self.assertEqual(kpis["Coincidencias top"], "4")

    def test_bar_figure_uses_valid_dark_plotly_layout(self) -> None:
        fig = build_bar_figure(_ranking(), "delta_max")
        encoded = fig.to_plotly_json()

        self.assertEqual(encoded["layout"]["paper_bgcolor"], "#0B1020")
        self.assertEqual(encoded["layout"]["plot_bgcolor"], "#0B1020")
        self.assertEqual(encoded["data"][0]["orientation"], "h")

    def test_removed_temporal_sections_from_app_source(self) -> None:
        source = Path("apps/streamlit/cooccurrence.py").read_text(encoding="utf-8").lower()

        self.assertNotIn("horizonte", source)
        self.assertNotIn("alerta futura", source)
        self.assertNotIn("comparar métodos", source)
        self.assertNotIn("bn heurística", source)
        self.assertNotIn("bn aprendida", source)
        self.assertIn("grupos", source)
        self.assertIn("pares", source)
        self.assertIn("st.tabs", source)


if __name__ == "__main__":
    unittest.main()
