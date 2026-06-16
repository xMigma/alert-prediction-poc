from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from alertas_tfg.cooccurrence import (
    COOCCURRENCE_COLUMNS,
    GROUP_COLUMNS,
    CooccurrenceConfig,
    build_cooccurrence_artifact_from_raw,
    build_cooccurrence_graph,
    build_cooccurrence_groups,
    build_cooccurrence_ranking,
    filter_cooccurrence_ranking,
    filter_group_internal_pairs,
)
from alertas_tfg.preprocessing.config import PreprocessingConfig
from alertas_tfg.preprocessing.cooccurrence import build_cooccurrence_data_from_raw
from alertas_tfg.preprocessing.supervised import build_supervised_dataset_from_raw


class CooccurrenceTfgTests(unittest.TestCase):
    def test_build_cooccurrence_ranking_calculates_support_probabilities_lift_and_jaccard(self) -> None:
        wide = pd.DataFrame(
            {
                "Host": ["h1"] * 5,
                "timestamp": pd.date_range("2026-01-01", periods=5, freq="5min"),
                "svc_a": [1, 1, 0, 0, 1],
                "svc_b": [1, 0, 1, 0, 1],
            }
        )
        service_map = pd.DataFrame(
            {
                "service_key": ["a", "b"],
                "service": ["A", "B"],
                "node": ["svc_a", "svc_b"],
            }
        )

        ranking = build_cooccurrence_ranking(wide, service_map, min_support=1)
        row = ranking.iloc[0]

        self.assertEqual(int(row["support_a"]), 3)
        self.assertEqual(int(row["support_b"]), 3)
        self.assertEqual(int(row["support_both"]), 2)
        self.assertEqual(int(row["support_union"]), 4)
        self.assertAlmostEqual(float(row["jaccard"]), 0.5)
        self.assertAlmostEqual(float(row["p_b_given_a"]), 2 / 3)
        self.assertAlmostEqual(float(row["p_a_given_b"]), 2 / 3)
        self.assertAlmostEqual(float(row["delta_max"]), (2 / 3) - (3 / 5))
        self.assertAlmostEqual(float(row["lift_max"]), (2 / 3) / (3 / 5))

    def test_filter_cooccurrence_ranking_filters_support_service_and_top_rows(self) -> None:
        ranking = pd.DataFrame(
            {
                "service_a": ["svc_a", "svc_a", "svc_c"],
                "service_b": ["svc_b", "svc_c", "svc_d"],
                "service_a_label": ["A", "A", "C"],
                "service_b_label": ["B", "C", "D"],
                "p_a": [0.1, 0.1, 0.2],
                "p_b": [0.2, 0.3, 0.2],
                "p_b_given_a": [0.5, 0.6, 0.4],
                "p_a_given_b": [0.4, 0.5, 0.3],
                "delta_b_given_a": [0.3, 0.3, 0.2],
                "delta_a_given_b": [0.3, 0.4, 0.1],
                "delta_max": [0.3, 0.4, 0.2],
                "lift_b_given_a": [2.5, 2.0, 2.0],
                "lift_a_given_b": [4.0, 5.0, 1.5],
                "lift_max": [4.0, 5.0, 2.0],
                "jaccard": [0.2, 0.3, 0.9],
                "support_a": [10, 10, 8],
                "support_b": [8, 9, 7],
                "support_both": [4, 6, 2],
                "support_union": [14, 13, 13],
            }
        )

        result = filter_cooccurrence_ranking(ranking, service="A", min_support=5, top_rows=1, sort_by="delta_max")

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["service_b_label"], "C")



    def test_build_cooccurrence_graph_contains_expected_nodes_edges_and_filters_thresholds(self) -> None:
        ranking = pd.DataFrame(
            {
                "service_a": ["svc_a", "svc_b"],
                "service_b": ["svc_b", "svc_c"],
                "service_a_label": ["A", "B"],
                "service_b_label": ["B", "C"],
                "p_a": [0.1, 0.2],
                "p_b": [0.2, 0.3],
                "p_b_given_a": [0.6, 0.4],
                "p_a_given_b": [0.5, 0.3],
                "delta_b_given_a": [0.4, 0.1],
                "delta_a_given_b": [0.4, 0.1],
                "delta_max": [0.4, 0.1],
                "lift_b_given_a": [3.0, 1.3],
                "lift_a_given_b": [5.0, 1.5],
                "lift_max": [5.0, 1.5],
                "jaccard": [0.3, 0.1],
                "support_a": [10, 8],
                "support_b": [9, 7],
                "support_both": [6, 5],
                "support_union": [14, 10],
            }
        )

        graph = build_cooccurrence_graph(ranking, min_support=5, min_delta=0.3, min_jaccard=0.2)

        self.assertEqual(set(graph.nodes), {"svc_a", "svc_b"})
        self.assertTrue(graph.has_edge("svc_a", "svc_b"))
        self.assertFalse(graph.has_edge("svc_b", "svc_c"))
        self.assertEqual(graph.nodes["svc_a"]["label"], "A")
        self.assertAlmostEqual(float(graph.edges["svc_a", "svc_b"]["jaccard"]), 0.3)

    def test_build_cooccurrence_groups_connects_transitive_pairs(self) -> None:
        ranking = pd.DataFrame(
            {
                "service_a": ["svc_a", "svc_b", "svc_d"],
                "service_b": ["svc_b", "svc_c", "svc_e"],
                "service_a_label": ["A", "B", "D"],
                "service_b_label": ["B", "C", "E"],
                "p_a": [0.1, 0.2, 0.1],
                "p_b": [0.2, 0.3, 0.1],
                "p_b_given_a": [0.6, 0.7, 0.4],
                "p_a_given_b": [0.5, 0.6, 0.4],
                "delta_b_given_a": [0.4, 0.4, 0.3],
                "delta_a_given_b": [0.4, 0.4, 0.3],
                "delta_max": [0.4, 0.4, 0.3],
                "lift_b_given_a": [3.0, 2.3, 4.0],
                "lift_a_given_b": [5.0, 3.0, 4.0],
                "lift_max": [5.0, 3.0, 4.0],
                "jaccard": [0.3, 0.4, 0.2],
                "support_a": [10, 11, 8],
                "support_b": [9, 10, 7],
                "support_both": [6, 7, 5],
                "support_union": [14, 14, 10],
            }
        )

        groups = build_cooccurrence_groups(ranking, min_support=5, min_delta=0.35, min_jaccard=0.25)

        self.assertEqual(len(groups), 1)
        self.assertEqual(set(groups.iloc[0]["services"].split(", ")), {"A", "B", "C"})
        self.assertEqual(int(groups.iloc[0]["size"]), 3)
        self.assertEqual(int(groups.iloc[0]["internal_relations"]), 2)

    def test_build_cooccurrence_groups_filters_edges_under_threshold_and_hides_singletons(self) -> None:
        ranking = pd.DataFrame(
            {
                "service_a": ["svc_a", "svc_b"],
                "service_b": ["svc_b", "svc_c"],
                "service_a_label": ["A", "B"],
                "service_b_label": ["B", "C"],
                "p_a": [0.1, 0.2],
                "p_b": [0.2, 0.3],
                "p_b_given_a": [0.5, 0.4],
                "p_a_given_b": [0.4, 0.3],
                "delta_b_given_a": [0.3, 0.1],
                "delta_a_given_b": [0.3, 0.1],
                "delta_max": [0.3, 0.1],
                "lift_b_given_a": [2.5, 1.3],
                "lift_a_given_b": [4.0, 1.5],
                "lift_max": [4.0, 1.5],
                "jaccard": [0.3, 0.1],
                "support_a": [10, 8],
                "support_b": [8, 7],
                "support_both": [5, 5],
                "support_union": [13, 10],
            }
        )

        groups = build_cooccurrence_groups(ranking, min_support=5, min_delta=0.35)

        self.assertTrue(groups.empty)

    def test_filter_group_internal_pairs_returns_only_pairs_inside_selected_group(self) -> None:
        ranking = pd.DataFrame(
            {
                "service_a": ["svc_a", "svc_b", "svc_x"],
                "service_b": ["svc_b", "svc_c", "svc_y"],
                "service_a_label": ["A", "B", "X"],
                "service_b_label": ["B", "C", "Y"],
                "p_a": [0.1, 0.2, 0.1],
                "p_b": [0.2, 0.3, 0.1],
                "p_b_given_a": [0.6, 0.7, 0.4],
                "p_a_given_b": [0.5, 0.6, 0.4],
                "delta_b_given_a": [0.4, 0.4, 0.3],
                "delta_a_given_b": [0.4, 0.4, 0.3],
                "delta_max": [0.4, 0.4, 0.3],
                "lift_b_given_a": [3.0, 2.3, 4.0],
                "lift_a_given_b": [5.0, 3.0, 4.0],
                "lift_max": [5.0, 3.0, 4.0],
                "jaccard": [0.3, 0.4, 0.2],
                "support_a": [10, 11, 8],
                "support_b": [9, 10, 7],
                "support_both": [6, 7, 5],
                "support_union": [14, 14, 10],
            }
        )
        group = build_cooccurrence_groups(ranking, min_support=5).iloc[0]

        pairs = filter_group_internal_pairs(ranking, group, min_support=5)

        self.assertEqual(len(pairs), 2)
        self.assertEqual(set(pairs["service_a_label"]) | set(pairs["service_b_label"]), {"A", "B", "C"})

    def test_build_cooccurrence_data_from_raw_characterizes_raw_normalization(self) -> None:
        raw = pd.DataFrame(
            {
                " timestamp ": [
                    "2026-01-01 00:05:00",
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:05:00",
                    "2026-01-01 00:10:00",
                    "2026-01-01 00:00:00",
                    "invalid",
                    "2026-01-01 00:10:00",
                ],
                " host ": ["h1", "h1", "h1", "h1", "h1", "h1", "h1", None],
                " service ": [" Ping ", "Ping", "Ping", "PING", "Disk", "Disk", "Other", "Disk"],
                " status ": [" ok ", "OK", " critical ", " warning ", "unknown", "OK", "CRITICAL", "CRITICAL"],
                "Address": ["10.0.0.1"] * 8,
                "Client": ["client-a"] * 8,
            }
        )

        result = build_cooccurrence_data_from_raw(
            raw,
            CooccurrenceConfig(max_services=2, min_alert_rate=0.0, min_support=1),
        )

        ping_events = result.events.loc[result.events["Service"] == "ping"]
        self.assertEqual(
            list(zip(ping_events["timestamp"], ping_events["alerta"])),
            [
                (pd.Timestamp("2026-01-01 00:05:00"), 0),
                (pd.Timestamp("2026-01-01 00:05:00"), 1),
                (pd.Timestamp("2026-01-01 00:00:00"), 1),
            ],
        )
        self.assertEqual(set(result.events["Service"]), {"disk", "ping"})
        self.assertEqual(set(result.events["Service_label"]), {"Disk", "Ping"})
        self.assertTrue({"Address", "Client", "Status"}.isdisjoint(result.events.columns))
        self.assertEqual(
            result.series[["Host", "Service", "timestamp"]].to_dict("records"),
            sorted(
                result.series[["Host", "Service", "timestamp"]].to_dict("records"),
                key=lambda row: (row["Host"], row["Service"], row["timestamp"]),
            ),
        )
        reconstructed_ping = result.series.loc[result.series["Service"] == "ping"]
        self.assertEqual(reconstructed_ping["alerta"].tolist(), [1, 1, 1])

    def test_supervised_and_cooccurrence_flows_preserve_current_service_identity_difference(self) -> None:
        raw = pd.DataFrame(
            {
                "timestamp": [
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:05:00",
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:05:00",
                    "2026-01-01 00:00:00",
                    "2026-01-01 00:05:00",
                ],
                "Host": ["h1"] * 6,
                "Service": ["Ping", "Ping", " ping ", " ping ", "Disk", "Disk"],
                "Status": ["OK", "CRITICAL", "WARNING", "OK", "OK", "UNKNOWN"],
            }
        )

        supervised = build_supervised_dataset_from_raw(
            raw,
            PreprocessingConfig(frequency="5min", horizon_steps=1, windows={}),
        )
        cooccurrence = build_cooccurrence_data_from_raw(
            raw,
            CooccurrenceConfig(max_services=2, min_alert_rate=0.0, min_support=1),
        )

        self.assertEqual(set(supervised["Service"].astype(str)), {"Disk", "Ping", " ping "})
        self.assertEqual(set(cooccurrence.events["Service"]), {"disk", "ping"})
        self.assertEqual(len(cooccurrence.events.loc[cooccurrence.events["Service"] == "ping"]), 4)
        self.assertEqual(len(cooccurrence.series.loc[cooccurrence.series["Service"] == "ping"]), 2)

    def test_build_cooccurrence_data_from_raw_creates_current_wide_frame(self) -> None:
        timestamps = pd.date_range("2026-01-01", periods=4, freq="5min")
        rows = []
        for index, timestamp in enumerate(timestamps):
            rows.append({"Day": timestamp.strftime("%Y/%m/%d"), "Time": timestamp.strftime("%H:%M:%S"), "Host": "h1", "Service": "Ping", "Status": "CRITICAL" if index in {1, 2} else "OK"})
            rows.append({"Day": timestamp.strftime("%Y/%m/%d"), "Time": timestamp.strftime("%H:%M:%S"), "Host": "h1", "Service": "Disk", "Status": "WARNING" if index in {2, 3} else "OK"})

        result = build_cooccurrence_data_from_raw(
            pd.DataFrame(rows),
            CooccurrenceConfig(max_services=2, min_alert_rate=0.0, min_support=1),
        )

        self.assertIn("timestamp", result.wide.columns)
        self.assertEqual(len([column for column in result.wide.columns if column.startswith("svc_")]), 2)
        self.assertTrue(all(not column.endswith("_actual") for column in result.wide.columns))
        self.assertTrue(all(("new" + "_next") not in column for column in result.wide.columns))

    def test_build_cooccurrence_artifact_contract_on_small_csv(self) -> None:
        timestamps = pd.date_range("2026-01-01", periods=10, freq="5min")
        rows = []
        for index, timestamp in enumerate(timestamps):
            rows.append(
                {
                    "Day": timestamp.strftime("%Y/%m/%d"),
                    "Time": timestamp.strftime("%H:%M:%S"),
                    "Host": "h1",
                    "Address": "10.0.0.1",
                    "Service": "A",
                    "Status": "CRITICAL" if index in {1, 3, 5, 7} else "OK",
                    "Type": "HARD",
                    "Retry": 1,
                    "Output": "",
                    "Contact": "",
                    "Cmd": "",
                }
            )
            rows.append(
                {
                    "Day": timestamp.strftime("%Y/%m/%d"),
                    "Time": timestamp.strftime("%H:%M:%S"),
                    "Host": "h1",
                    "Address": "10.0.0.1",
                    "Service": "B",
                    "Status": "WARNING" if index in {1, 3, 6, 7} else "OK",
                    "Type": "HARD",
                    "Retry": 1,
                    "Output": "",
                    "Contact": "",
                    "Cmd": "",
                }
            )
        frame = pd.DataFrame(rows)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "raw.csv"
            path.write_text(
                "Informe Centreon\n"
                + "Day;Time;Host;Address;Service;Status;Type;Retry;Output;Contact;Cmd\n"
                + frame.to_csv(index=False, header=False, sep=";"),
                encoding="utf-8",
            )
            artifact = build_cooccurrence_artifact_from_raw(
                pd.read_csv(path, sep=";", skiprows=1),
                CooccurrenceConfig(
                    hostgroup="demo",
                    max_services=2,
                    min_alert_rate=0.0,
                    top_rows=10,
                    min_support=1,
                ),
                input_source=str(path),
            )

        self.assertEqual(artifact.metadata["analysis_type"], "cooccurrence")
        self.assertEqual(artifact.metadata["services_selected"], 2)
        self.assertIn("pairs", artifact.metadata)
        self.assertIn("groups", artifact.metadata)
        self.assertIn("largest_group_size", artifact.metadata)
        self.assertFalse(artifact.cooccurrence_ranking.empty)
        self.assertFalse(artifact.cooccurrence_groups.empty)
        self.assertEqual(artifact.cooccurrence_ranking.columns.tolist(), COOCCURRENCE_COLUMNS)
        self.assertEqual(artifact.cooccurrence_groups.columns.tolist(), GROUP_COLUMNS)
        self.assertTrue(artifact.executive_summary)
        self.assertIn("service", artifact.service_map.columns)
        self.assertIn("input_source", artifact.metadata)
        self.assertFalse(hasattr(artifact, "method_rankings"))
        self.assertFalse(hasattr(artifact, "method_edges"))
        self.assertFalse(hasattr(artifact, "learned_edges"))


if __name__ == "__main__":
    unittest.main()
