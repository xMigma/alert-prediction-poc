from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
TFG_ROOT = APP_DIR.parents[1]
from alertas_tfg.cooccurrence import (
    SORT_COLUMNS,
    CooccurrenceArtifact,
    build_cooccurrence_graph,
    build_cooccurrence_groups,
    cooccurrence_service_options,
    executive_sentence,
    filter_cooccurrence_ranking,
    filter_group_internal_pairs,
    group_sentence,
    load_cooccurrence_artifact,
)

CLIENTS_ROOT = TFG_ROOT / "data" / "clients"
DEFAULT_CLIENT = "Cliente_A"
DARK_BG = "#0B1020"
GRID = "rgba(148, 163, 184, 0.18)"
TEXT = "#E5E7EB"
MUTED = "#CBD5E1"
BAR_COLOR = "#38BDF8"
GROUP_COLOR = "#22C55E"
GRAPH_COLORS = ["#38BDF8", "#22C55E", "#F59E0B", "#A78BFA", "#F43F5E", "#14B8A6", "#EAB308", "#FB7185"]

def available_clients() -> list[str]:
    if not CLIENTS_ROOT.exists():
        return [DEFAULT_CLIENT]
    clients = sorted(path.name for path in CLIENTS_ROOT.iterdir() if path.is_dir())
    return clients or [DEFAULT_CLIENT]


def artifact_path_for_client(client: str) -> Path:
    return CLIENTS_ROOT / client / "causal" / "demo_artifact.joblib"


@st.cache_resource(show_spinner=False)
def cached_artifact(path: str, modified_at: float) -> CooccurrenceArtifact:
    _ = modified_at
    return load_cooccurrence_artifact(Path(path))


def pp(value: float) -> str:
    return f"{float(value) * 100:.1f} pp"


def require_current_artifact(artifact: CooccurrenceArtifact) -> bool:
    return hasattr(artifact, "cooccurrence_ranking") and hasattr(artifact, "cooccurrence_groups")


def filter_ranking(
    artifact_or_frame: CooccurrenceArtifact | pd.DataFrame,
    service: str = "Todos",
    min_support: int = 1,
    min_delta: float = 0.0,
    min_jaccard: float = 0.0,
    top_n: int | None = None,
    sort_by: str = "delta_max",
) -> pd.DataFrame:
    frame = artifact_or_frame.cooccurrence_ranking if hasattr(artifact_or_frame, "cooccurrence_ranking") else artifact_or_frame
    return filter_cooccurrence_ranking(
        frame,
        service=service,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
        top_rows=top_n,
        sort_by=sort_by,
    )


def filter_groups(
    artifact_or_frame: CooccurrenceArtifact | pd.DataFrame,
    *,
    min_support: int = 1,
    min_delta: float = 0.0,
    min_jaccard: float = 0.0,
) -> pd.DataFrame:
    frame = artifact_or_frame.cooccurrence_ranking if hasattr(artifact_or_frame, "cooccurrence_ranking") else artifact_or_frame
    return build_cooccurrence_groups(
        frame,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
    )


def service_options(artifact: CooccurrenceArtifact) -> list[str]:
    return cooccurrence_service_options(artifact.cooccurrence_ranking)


def build_kpis(artifact: CooccurrenceArtifact, ranking: pd.DataFrame) -> dict[str, str]:
    top = ranking.iloc[0] if not ranking.empty else None
    return {
        "Servicios analizados": str(getattr(artifact, "metadata", {}).get("services_selected", len(getattr(artifact, "service_map", [])))),
        "Pares encontrados": str(len(ranking)),
        "Mayor delta": pp(float(top["delta_max"])) if top is not None else "-",
        "Mayor Jaccard": f"{float(ranking['jaccard'].max()):.3f}" if not ranking.empty else "-",
        "Coincidencias top": str(int(float(top["support_both"]))) if top is not None else "-",
    }


def build_group_kpis(groups: pd.DataFrame) -> dict[str, str]:
    if groups.empty:
        return {
            "Grupos encontrados": "0",
            "Mayor grupo": "-",
            "Servicios agrupados": "0",
            "Coincidencias top": "-",
        }
    return {
        "Grupos encontrados": str(len(groups)),
        "Mayor grupo": str(int(groups["size"].max())),
        "Servicios agrupados": str(int(groups["size"].sum())),
        "Coincidencias top": str(int(groups["support_both_max"].max())),
    }


def display_kpis(kpis: dict[str, str]) -> None:
    for column, (label, value) in zip(st.columns(len(kpis)), kpis.items()):
        column.metric(label, value)


def relation_label(row: pd.Series) -> str:
    return f"{row['service_a_label']} <-> {row['service_b_label']}"


def group_label(row: pd.Series) -> str:
    return f"Grupo {int(row['group_id'])} ({int(row['size'])} servicios)"


def build_bar_figure(ranking: pd.DataFrame, sort_by: str = "delta_max") -> go.Figure:
    fig = go.Figure()
    metric_label = SORT_COLUMNS.get(sort_by, sort_by)
    if ranking.empty:
        fig.update_layout(
            height=320,
            paper_bgcolor=DARK_BG,
            plot_bgcolor=DARK_BG,
            font=dict(color=TEXT),
            annotations=[dict(text="No hay pares para este filtro", showarrow=False, font=dict(color=TEXT))],
        )
        return fig

    plot = ranking.iloc[::-1].copy()
    plot["relation"] = plot.apply(relation_label, axis=1)
    x_values = plot[sort_by] * 100 if sort_by in {"delta_max", "jaccard"} else plot[sort_by]
    suffix = "%" if sort_by in {"delta_max", "jaccard"} else "x"
    fig.add_trace(
        go.Bar(
            x=x_values,
            y=plot["relation"],
            orientation="h",
            marker=dict(color=BAR_COLOR),
            customdata=plot[["p_b_given_a", "p_a_given_b", "delta_max", "lift_max", "jaccard", "support_both"]].to_numpy(),
            hovertemplate=(
                "%{y}<br>" + metric_label + f"=%{{x:.2f}}{suffix}"
                "<br>P(B|A)=%{customdata[0]:.3f}"
                "<br>P(A|B)=%{customdata[1]:.3f}"
                "<br>Delta max=%{customdata[2]:.3f}"
                "<br>Lift max=%{customdata[3]:.3f}"
                "<br>Jaccard=%{customdata[4]:.3f}"
                "<br>Coincidencias=%{customdata[5]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=max(320, 38 * len(plot) + 120),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT),
        margin=dict(l=20, r=20, t=30, b=40),
        xaxis=dict(title=dict(text=metric_label, font=dict(color=TEXT)), gridcolor=GRID, tickfont=dict(color=MUTED), zerolinecolor=GRID),
        yaxis=dict(tickfont=dict(color=TEXT), automargin=True),
        showlegend=False,
    )
    return fig


def build_group_bar_figure(groups: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if groups.empty:
        fig.update_layout(
            height=320,
            paper_bgcolor=DARK_BG,
            plot_bgcolor=DARK_BG,
            font=dict(color=TEXT),
            annotations=[dict(text="No hay grupos para este filtro", showarrow=False, font=dict(color=TEXT))],
        )
        return fig

    plot = groups.iloc[::-1].copy()
    plot["label"] = plot.apply(group_label, axis=1)
    fig.add_trace(
        go.Bar(
            x=plot["internal_relations"],
            y=plot["label"],
            orientation="h",
            marker=dict(color=GROUP_COLOR),
            customdata=plot[["size", "delta_mean", "jaccard_mean", "support_both_max"]].to_numpy(),
            hovertemplate=(
                "%{y}<br>Relaciones internas=%{x}"
                "<br>Tamano=%{customdata[0]}"
                "<br>Delta medio=%{customdata[1]:.3f}"
                "<br>Jaccard medio=%{customdata[2]:.3f}"
                "<br>Coincidencias max=%{customdata[3]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=max(320, 46 * len(plot) + 120),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT),
        margin=dict(l=20, r=20, t=30, b=40),
        xaxis=dict(title=dict(text="Relaciones internas", font=dict(color=TEXT)), gridcolor=GRID, tickfont=dict(color=MUTED), zerolinecolor=GRID),
        yaxis=dict(tickfont=dict(color=TEXT), automargin=True),
        showlegend=False,
    )
    return fig


def build_graph_figure(graph: nx.Graph) -> go.Figure:
    fig = go.Figure()
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        fig.update_layout(
            height=520,
            paper_bgcolor=DARK_BG,
            plot_bgcolor=DARK_BG,
            font=dict(color=TEXT),
            annotations=[dict(text="No hay grafo para este filtro", showarrow=False, font=dict(color=TEXT))],
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    components = [sorted(component) for component in nx.connected_components(graph)]
    component_by_node = {node: index + 1 for index, component in enumerate(components) for node in component}
    color_by_node = {node: GRAPH_COLORS[(component_by_node[node] - 1) % len(GRAPH_COLORS)] for node in graph.nodes}
    pos = nx.spring_layout(graph, seed=42, weight="jaccard", k=0.8)

    for source, target, data in graph.edges(data=True):
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        jaccard = float(data.get("jaccard", 0.0))
        width = 1.0 + 5.0 * jaccard
        opacity = min(0.85, 0.25 + 0.65 * jaccard)
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=width, color=f"rgba(148, 163, 184, {opacity:.3f})"),
                hoverinfo="text",
                text=(
                    f"{data.get('service_a_label', source)} <-> {data.get('service_b_label', target)}"
                    f"<br>Delta max={float(data.get('delta_max', 0.0)):.3f}"
                    f"<br>Lift max={float(data.get('lift_max', 0.0)):.3f}"
                    f"<br>Jaccard={jaccard:.3f}"
                    f"<br>Coincidencias={int(data.get('support_both', 0))}"
                ),
                showlegend=False,
            )
        )

    node_x = []
    node_y = []
    node_text = []
    node_colors = []
    node_sizes = []
    for node in graph.nodes:
        x, y = pos[node]
        degree = int(graph.degree(node))
        node_x.append(x)
        node_y.append(y)
        node_colors.append(color_by_node[node])
        node_sizes.append(16 + 5 * degree)
        node_text.append(
            f"{graph.nodes[node].get('label', node)}"
            f"<br>Grupo={component_by_node[node]}"
            f"<br>Conexiones={degree}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=[graph.nodes[node].get("label", node) for node in graph.nodes],
            textposition="top center",
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(size=node_sizes, color=node_colors, line=dict(width=1.5, color="#E5E7EB")),
            textfont=dict(color=TEXT, size=11),
            showlegend=False,
        )
    )

    fig.update_layout(
        height=620,
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT),
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


def render_ranking_table(ranking: pd.DataFrame) -> None:
    table = ranking[["service_a_label", "service_b_label", "p_b_given_a", "p_a_given_b", "delta_max", "lift_max", "jaccard", "support_both"]].rename(
        columns={
            "service_a_label": "Servicio A",
            "service_b_label": "Servicio B",
            "p_b_given_a": "P(B|A)",
            "p_a_given_b": "P(A|B)",
            "delta_max": "Delta max",
            "lift_max": "Lift max",
            "jaccard": "Jaccard",
            "support_both": "Coincidencias",
        }
    )
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "P(B|A)": st.column_config.NumberColumn(format="%.3f"),
            "P(A|B)": st.column_config.NumberColumn(format="%.3f"),
            "Delta max": st.column_config.NumberColumn(format="%.3f"),
            "Lift max": st.column_config.NumberColumn(format="%.3f"),
            "Jaccard": st.column_config.NumberColumn(format="%.3f"),
        },
    )


def render_groups_table(groups: pd.DataFrame) -> None:
    table = groups[["group_id", "services", "size", "internal_relations", "delta_mean", "jaccard_mean", "support_both_max"]].rename(
        columns={
            "group_id": "Grupo",
            "services": "Servicios",
            "size": "Tamano",
            "internal_relations": "Relaciones internas",
            "delta_mean": "Delta medio",
            "jaccard_mean": "Jaccard medio",
            "support_both_max": "Coincidencias max",
        }
    )
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Delta medio": st.column_config.NumberColumn(format="%.3f"),
            "Jaccard medio": st.column_config.NumberColumn(format="%.3f"),
        },
    )


def render_groups_tab(artifact: CooccurrenceArtifact, groups: pd.DataFrame, min_support: int, min_delta: float, min_jaccard: float, sort_by: str) -> None:
    display_kpis(build_group_kpis(groups))
    if groups.empty:
        st.info("No hay grupos para este filtro.")
        return

    graph = build_cooccurrence_graph(
        artifact.cooccurrence_ranking,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
    )
    st.success(group_sentence(groups.iloc[0]))
    st.plotly_chart(build_graph_figure(graph), width="stretch")
    st.plotly_chart(build_group_bar_figure(groups), width="stretch")
    st.subheader("Grupos principales")
    render_groups_table(groups)

    labels = [group_label(row) for _, row in groups.iterrows()]
    selected = st.selectbox("Detalle del grupo", labels, index=0)
    group = groups.iloc[labels.index(selected)]
    st.caption(str(group["services"]))
    internal_pairs = filter_group_internal_pairs(
        artifact.cooccurrence_ranking,
        group,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
        sort_by=sort_by,
    )
    render_ranking_table(internal_pairs)


def render_pairs_tab(
    artifact: CooccurrenceArtifact,
    service: str,
    min_support: int,
    min_delta: float,
    min_jaccard: float,
    top_n: int,
    sort_by: str,
) -> None:
    ranking = filter_ranking(
        artifact,
        service=service,
        min_support=min_support,
        min_delta=min_delta,
        min_jaccard=min_jaccard,
        top_n=top_n,
        sort_by=sort_by,
    )
    display_kpis(build_kpis(artifact, ranking))
    if ranking.empty:
        st.info("No hay pares para este filtro.")
        return

    st.success(executive_sentence(ranking.iloc[0]))
    st.plotly_chart(build_bar_figure(ranking, sort_by), width="stretch")
    st.subheader("Pares principales")
    render_ranking_table(ranking)


def render_app() -> None:
    st.title("Co-ocurrencia de alertas")
    st.caption("VERSION PUBLICA SINTETICA - alertas-tfg-poc")
    st.caption("Agrupa servicios que suelen estar en alerta al mismo tiempo en el historico reconstruido.")

    with st.sidebar:
        st.header("Filtros")
        clients = available_clients()
        client = st.selectbox("Cliente", clients, index=clients.index(DEFAULT_CLIENT) if DEFAULT_CLIENT in clients else 0)
        artifact_path = artifact_path_for_client(client)
        top_n = st.slider("Relaciones", 5, 25, 10, 5)
        min_support = st.slider("Soporte minimo", 1, 50, 5, 1)
        min_delta = st.slider("Delta minimo", 0.0, 100.0, 0.0, 1.0) / 100.0
        min_jaccard = st.slider("Jaccard minimo", 0.0, 1.0, 0.0, 0.05)
        sort_by = st.selectbox("Ordenar pares por", list(SORT_COLUMNS), index=0, format_func=lambda value: SORT_COLUMNS[value])

    if not artifact_path.exists():
        st.warning(f"No existe artefacto de co-ocurrencia. Generarlo con: python scripts/build_cooccurrence_demo_artifact.py --client {client}")
        return

    artifact = cached_artifact(str(artifact_path), artifact_path.stat().st_mtime)
    if not require_current_artifact(artifact):
        st.warning(f"Artefacto incompatible. Regenerarlo con: python scripts/build_cooccurrence_demo_artifact.py --client {client}")
        return

    service = st.sidebar.selectbox("Servicio implicado", service_options(artifact))
    groups = filter_groups(artifact, min_support=min_support, min_delta=min_delta, min_jaccard=min_jaccard)

    start = artifact.metadata.get("start_timestamp", "-")[:10]
    end = artifact.metadata.get("end_timestamp", "-")[:10]
    st.caption(f"Historico: {start} a {end}. Cliente: {artifact.metadata.get('hostgroup', client)}")

    groups_tab, pairs_tab = st.tabs(["Grupos", "Pares"])
    with groups_tab:
        render_groups_tab(artifact, groups, min_support, min_delta, min_jaccard, sort_by)
    with pairs_tab:
        render_pairs_tab(artifact, service, min_support, min_delta, min_jaccard, top_n, sort_by)

