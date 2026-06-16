from __future__ import annotations

from itertools import combinations

import networkx as nx
import pandas as pd

COOCCURRENCE_COLUMNS = [
    "service_a",
    "service_b",
    "service_a_label",
    "service_b_label",
    "p_a",
    "p_b",
    "p_b_given_a",
    "p_a_given_b",
    "delta_b_given_a",
    "delta_a_given_b",
    "delta_max",
    "lift_b_given_a",
    "lift_a_given_b",
    "lift_max",
    "jaccard",
    "support_a",
    "support_b",
    "support_both",
    "support_union",
]

GROUP_COLUMNS = [
    "group_id",
    "service_nodes",
    "services",
    "size",
    "internal_relations",
    "delta_mean",
    "jaccard_mean",
    "lift_max",
    "support_both_max",
    "top_pair",
]

SORT_COLUMNS = {
    "delta_max": "Delta condicional",
    "lift_max": "Lift",
    "jaccard": "Jaccard",
}


def service_labels(service_map: pd.DataFrame) -> dict[str, str]:
    if service_map.empty:
        return {}
    return dict(zip(service_map["node"].astype(str), service_map["service"].astype(str)))


def empty_cooccurrence_ranking() -> pd.DataFrame:
    return pd.DataFrame(columns=COOCCURRENCE_COLUMNS)


def empty_cooccurrence_groups() -> pd.DataFrame:
    return pd.DataFrame(columns=GROUP_COLUMNS)


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def build_cooccurrence_ranking(
    wide: pd.DataFrame,
    service_map: pd.DataFrame,
    *,
    min_support: int = 1,
    top_rows: int | None = None,
    sort_by: str = "delta_max",
) -> pd.DataFrame:
    """Calcula pares de servicios que estan en alerta en el mismo bucket."""
    service_cols = [column for column in wide.columns if str(column).startswith("svc_")]
    labels = service_labels(service_map)
    total = int(len(wide))
    rows: list[dict[str, object]] = []

    if total == 0 or len(service_cols) < 2:
        return empty_cooccurrence_ranking()

    binary = wide[service_cols].astype("int8")
    for service_a, service_b in combinations(service_cols, 2):
        a = binary[service_a].eq(1)
        b = binary[service_b].eq(1)
        support_a = int(a.sum())
        support_b = int(b.sum())
        support_both = int((a & b).sum())
        support_union = int((a | b).sum())
        if support_both < min_support:
            continue

        p_a = _ratio(support_a, total)
        p_b = _ratio(support_b, total)
        p_b_given_a = _ratio(support_both, support_a)
        p_a_given_b = _ratio(support_both, support_b)
        delta_b_given_a = p_b_given_a - p_b
        delta_a_given_b = p_a_given_b - p_a
        lift_b_given_a = _ratio(p_b_given_a, p_b)
        lift_a_given_b = _ratio(p_a_given_b, p_a)

        rows.append(
            {
                "service_a": service_a,
                "service_b": service_b,
                "service_a_label": labels.get(service_a, service_a.removeprefix("svc_").replace("_", " ")),
                "service_b_label": labels.get(service_b, service_b.removeprefix("svc_").replace("_", " ")),
                "p_a": p_a,
                "p_b": p_b,
                "p_b_given_a": p_b_given_a,
                "p_a_given_b": p_a_given_b,
                "delta_b_given_a": delta_b_given_a,
                "delta_a_given_b": delta_a_given_b,
                "delta_max": max(delta_b_given_a, delta_a_given_b),
                "lift_b_given_a": lift_b_given_a,
                "lift_a_given_b": lift_a_given_b,
                "lift_max": max(lift_b_given_a, lift_a_given_b),
                "jaccard": _ratio(support_both, support_union),
                "support_a": support_a,
                "support_b": support_b,
                "support_both": support_both,
                "support_union": support_union,
            }
        )

    ranking = pd.DataFrame(rows, columns=COOCCURRENCE_COLUMNS)
    return filter_cooccurrence_ranking(ranking, min_support=min_support, top_rows=top_rows, sort_by=sort_by)


def filter_cooccurrence_ranking(
    ranking: pd.DataFrame,
    *,
    service: str = "Todos",
    min_support: int = 1,
    min_delta: float = 0.0,
    min_jaccard: float = 0.0,
    top_rows: int | None = None,
    sort_by: str = "delta_max",
) -> pd.DataFrame:
    if ranking.empty:
        return empty_cooccurrence_ranking()
    if sort_by not in SORT_COLUMNS:
        raise ValueError(f"Metrica de ordenacion no soportada: {sort_by}")

    out = ranking.copy()
    out = out.loc[
        (out["support_both"].astype(int) >= int(min_support))
        & (out["delta_max"].astype(float) >= float(min_delta))
        & (out["jaccard"].astype(float) >= float(min_jaccard))
    ]
    if service != "Todos":
        mask = (out["service_a_label"].astype(str) == service) | (out["service_b_label"].astype(str) == service)
        out = out.loc[mask]
    out = out.sort_values([sort_by, "support_both", "jaccard"], ascending=[False, False, False])
    if top_rows is not None:
        out = out.head(top_rows)
    return out.reset_index(drop=True)


def cooccurrence_service_options(ranking: pd.DataFrame) -> list[str]:
    if ranking.empty:
        return ["Todos"]
    services = sorted(set(ranking["service_a_label"].astype(str)) | set(ranking["service_b_label"].astype(str)))
    return ["Todos", *services]


def executive_sentence(row: pd.Series) -> str:
    if float(row["delta_b_given_a"]) >= float(row["delta_a_given_b"]):
        source = row["service_a_label"]
        target = row["service_b_label"]
        base = row["p_b"]
        conditional = row["p_b_given_a"]
        delta = row["delta_b_given_a"]
        lift = row["lift_b_given_a"]
    else:
        source = row["service_b_label"]
        target = row["service_a_label"]
        base = row["p_a"]
        conditional = row["p_a_given_b"]
        delta = row["delta_a_given_b"]
        lift = row["lift_a_given_b"]
    return (
        f"Cuando {source} esta activa, {target} aparece mas de lo habitual: "
        f"pasa de {base:.1%} a {conditional:.1%} "
        f"({delta * 100:.1f} pp, lift {lift:.2f}x). "
        f"Coinciden en {int(row['support_both'])} buckets; Jaccard={float(row['jaccard']):.3f}."
    )


def _filtered_group_edges(
    ranking: pd.DataFrame,
    *,
    min_support: int = 1,
    min_delta: float = 0.0,
    min_jaccard: float = 0.0,
) -> pd.DataFrame:
    if ranking.empty:
        return empty_cooccurrence_ranking()
    return ranking.loc[
        (ranking["support_both"].astype(int) >= int(min_support))
        & (ranking["delta_max"].astype(float) >= float(min_delta))
        & (ranking["jaccard"].astype(float) >= float(min_jaccard))
    ].copy()


def build_cooccurrence_graph(
    ranking: pd.DataFrame,
    *,
    min_support: int = 1,
    min_delta: float = 0.0,
    min_jaccard: float = 0.0,
) -> nx.Graph:
    """Construye un grafo no dirigido de co-ocurrencias que superan los umbrales."""
    graph = nx.Graph()
    edges = _filtered_group_edges(
        ranking,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
    )
    if edges.empty:
        return graph

    for row in edges.itertuples(index=False):
        service_a = str(row.service_a)
        service_b = str(row.service_b)
        graph.add_node(service_a, label=str(row.service_a_label))
        graph.add_node(service_b, label=str(row.service_b_label))
        graph.add_edge(
            service_a,
            service_b,
            service_a_label=str(row.service_a_label),
            service_b_label=str(row.service_b_label),
            delta_max=float(row.delta_max),
            lift_max=float(row.lift_max),
            jaccard=float(row.jaccard),
            support_both=int(row.support_both),
        )
    return graph


def graph_components_table(graph: nx.Graph, ranking: pd.DataFrame) -> pd.DataFrame:
    """Resume los componentes conectados del grafo en la tabla usada por la app."""
    if graph.number_of_edges() == 0:
        return empty_cooccurrence_groups()

    rows: list[dict[str, object]] = []
    for component in nx.connected_components(graph):
        if len(component) <= 1:
            continue
        internal = ranking.loc[ranking["service_a"].isin(component) & ranking["service_b"].isin(component)].copy()
        if internal.empty:
            continue
        top = internal.sort_values(["delta_max", "support_both", "jaccard"], ascending=[False, False, False]).iloc[0]
        service_names = sorted(str(graph.nodes[node].get("label", node)) for node in component)
        rows.append(
            {
                "group_id": 0,
                "service_nodes": " | ".join(sorted(component)),
                "services": ", ".join(service_names),
                "size": len(component),
                "internal_relations": int(len(internal)),
                "delta_mean": float(internal["delta_max"].mean()),
                "jaccard_mean": float(internal["jaccard"].mean()),
                "lift_max": float(internal["lift_max"].max()),
                "support_both_max": int(internal["support_both"].max()),
                "top_pair": f"{top['service_a_label']} <-> {top['service_b_label']}",
            }
        )

    groups = pd.DataFrame(rows, columns=GROUP_COLUMNS)
    if groups.empty:
        return empty_cooccurrence_groups()
    groups = groups.sort_values(
        ["size", "internal_relations", "delta_mean", "jaccard_mean"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    groups["group_id"] = [index + 1 for index in range(len(groups))]
    return groups[GROUP_COLUMNS]


def build_cooccurrence_groups(
    ranking: pd.DataFrame,
    *,
    min_support: int = 1,
    min_delta: float = 0.0,
    min_jaccard: float = 0.0,
) -> pd.DataFrame:
    """Agrupa servicios conectados por co-ocurrencias que superan los umbrales."""
    edges = _filtered_group_edges(
        ranking,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
    )
    graph = build_cooccurrence_graph(
        edges,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
    )
    return graph_components_table(graph, edges)


def filter_group_internal_pairs(
    ranking: pd.DataFrame,
    group: pd.Series,
    *,
    min_support: int = 1,
    min_delta: float = 0.0,
    min_jaccard: float = 0.0,
    sort_by: str = "delta_max",
) -> pd.DataFrame:
    if ranking.empty or group is None:
        return empty_cooccurrence_ranking()
    if sort_by not in SORT_COLUMNS:
        raise ValueError(f"Metrica de ordenacion no soportada: {sort_by}")
    nodes = {node.strip() for node in str(group["service_nodes"]).split("|") if node.strip()}
    if not nodes:
        return empty_cooccurrence_ranking()
    pairs = _filtered_group_edges(
        ranking,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
    )
    pairs = pairs.loc[pairs["service_a"].isin(nodes) & pairs["service_b"].isin(nodes)].copy()
    if pairs.empty:
        return empty_cooccurrence_ranking()
    return pairs.sort_values([sort_by, "support_both", "jaccard"], ascending=[False, False, False]).reset_index(drop=True)


def group_sentence(group: pd.Series) -> str:
    return (
        f"El grupo {int(group['group_id'])} reune {group['services']} porque presentan "
        f"{int(group['internal_relations'])} co-ocurrencias recurrentes en el historico. "
        f"Su delta medio es {float(group['delta_mean']) * 100:.1f} pp y "
        f"su Jaccard medio es {float(group['jaccard_mean']):.3f}."
    )
