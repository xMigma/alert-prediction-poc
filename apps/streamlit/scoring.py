from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
RUNS_ROOT = REPO_ROOT / "outputs" / "runs"
TARGET_COLUMN = "target_future_30m"
CURRENT_ALERT_COLUMN = "is_alerta_actual"
RUN_REQUIRED_FILES = ("manifest.json", "model.joblib", "predictions.csv")


@dataclass(frozen=True)
class RunInfo:
    run_dir: Path
    run_name: str
    client: str
    model_name: str
    threshold: float
    metrics: dict[str, Any]
    manifest: dict[str, Any]

    @property
    def label(self) -> str:
        f1 = self.metrics.get("f1")
        suffix = f" | F1 {float(f1):.3f}" if f1 is not None else ""
        return f"{self.model_name} | {self.run_name}{suffix}"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def discover_model_runs(runs_root: Path = RUNS_ROOT) -> list[RunInfo]:
    if not runs_root.exists():
        return []

    runs: list[RunInfo] = []
    for manifest_path in sorted(runs_root.glob("*/manifest.json")):
        run_dir = manifest_path.parent
        if not all((run_dir / filename).exists() for filename in RUN_REQUIRED_FILES):
            continue

        try:
            manifest = load_manifest(manifest_path)
        except (OSError, json.JSONDecodeError):
            continue

        metrics = manifest.get("metrics") or {}
        runs.append(
            RunInfo(
                run_dir=run_dir,
                run_name=str(manifest.get("run_name") or run_dir.name),
                client=str(manifest.get("client") or "unknown"),
                model_name=str(manifest.get("model_name") or "modelo"),
                threshold=_safe_float(manifest.get("threshold") or metrics.get("threshold"), 0.5),
                metrics=metrics,
                manifest=manifest,
            )
        )

    return sorted(
        runs,
        key=lambda run: (
            run.client.lower(),
            -_safe_float(run.metrics.get("f1"), -1.0),
            run.model_name.lower(),
            run.run_name.lower(),
        ),
    )



@st.cache_data
def load_runs() -> list[RunInfo]:
    return discover_model_runs()


@st.cache_data
def load_predictions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def risk_label(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "Alta"
    if probability >= max(0.45, threshold * 0.7):
        return "Media"
    return "Baja"


def apply_threshold_view(scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = scored.copy()
    out["p_alerta"] = pd.to_numeric(out["p_alerta"], errors="coerce")
    out["y_pred"] = (out["p_alerta"] >= threshold).astype("int8")
    out["risk_band"] = out["p_alerta"].apply(lambda value: risk_label(float(value), threshold))
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    if TARGET_COLUMN in out.columns:
        out[TARGET_COLUMN] = pd.to_numeric(out[TARGET_COLUMN], errors="coerce")
    return add_prediction_result(out)


def add_prediction_result(scored: pd.DataFrame) -> pd.DataFrame:
    out = scored.copy()
    if TARGET_COLUMN not in out.columns or "y_pred" not in out.columns:
        out["prediction_result"] = "Sin etiqueta real"
        return out

    target = pd.to_numeric(out[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)
    pred = pd.to_numeric(out["y_pred"], errors="coerce").fillna(0).astype(int)
    out["prediction_result"] = "Correcto sin alerta"
    out.loc[(pred == 1) & (target == 1), "prediction_result"] = "Acierto"
    out.loc[(pred == 1) & (target == 0), "prediction_result"] = "Falso positivo"
    out.loc[(pred == 0) & (target == 1), "prediction_result"] = "No detectada"
    return out


def filter_for_metrics(scored: pd.DataFrame, evaluation_filter: str | None) -> pd.DataFrame:
    if evaluation_filter == "current_ok_only" and CURRENT_ALERT_COLUMN in scored.columns:
        return scored[scored[CURRENT_ALERT_COLUMN].eq(0)].copy()
    return scored.copy()


def recompute_threshold_metrics(scored: pd.DataFrame, evaluation_filter: str | None = None) -> dict[str, Any] | None:
    if TARGET_COLUMN not in scored.columns or "y_pred" not in scored.columns:
        return None

    base = filter_for_metrics(scored, evaluation_filter).dropna(subset=[TARGET_COLUMN, "y_pred"])
    if base.empty:
        return None

    target = pd.to_numeric(base[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)
    pred = pd.to_numeric(base["y_pred"], errors="coerce").fillna(0).astype(int)
    tp = int(((target == 1) & (pred == 1)).sum())
    fp = int(((target == 0) & (pred == 1)).sum())
    fn = int(((target == 1) & (pred == 0)).sum())
    tn = int(((target == 0) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "rows_eval": int(len(base)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positivos_predichos": int((pred == 1).sum()),
        "positivos_reales": int((target == 1).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def metric_text(value: Any, decimals: int = 3) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.{decimals}f}"


def select_run(runs: list[RunInfo]) -> tuple[RunInfo, float]:
    clients = sorted({run.client for run in runs})
    default_client = clients.index("Cliente_A") if "Cliente_A" in clients else 0
    client = st.sidebar.selectbox("Cliente", clients, index=default_client)

    client_runs = [run for run in runs if run.client == client]
    labels = [run.label for run in client_runs]
    selected_label = st.sidebar.selectbox("Modelo", labels)
    run = client_runs[labels.index(selected_label)]

    use_saved_threshold = st.sidebar.checkbox("Usar threshold del run", value=True)
    if use_saved_threshold:
        threshold = run.threshold
        st.sidebar.slider("Threshold", 0.0, 1.0, threshold, 0.01, disabled=True)
    else:
        threshold = st.sidebar.slider("Threshold", 0.0, 1.0, run.threshold, 0.01)

    return run, threshold


def default_scope(scored: pd.DataFrame) -> tuple[str | None, str | None]:
    if not {"Host", "Service", "p_alerta"}.issubset(scored.columns):
        return None, None
    candidates = scored.dropna(subset=["Host", "Service", "p_alerta"]).copy()
    if candidates.empty:
        return None, None
    ranking = (
        candidates.groupby(["Host", "Service"], as_index=False)["p_alerta"]
        .max()
        .sort_values(["p_alerta", "Host", "Service"], ascending=[False, True, True])
    )
    top = ranking.iloc[0]
    return str(top["Host"]), str(top["Service"])


def filter_scope(scored: pd.DataFrame) -> pd.DataFrame:
    out = scored
    default_host, default_service = default_scope(scored)
    if "Host" in scored.columns:
        hosts = sorted(scored["Host"].dropna().astype(str).unique())
        host_index = hosts.index(default_host) if default_host in hosts else 0
        host = st.sidebar.selectbox("Host", hosts, index=host_index)
        out = out[out["Host"].astype(str) == host]
    if "Service" in scored.columns:
        services = sorted(out["Service"].dropna().astype(str).unique())
        service_index = services.index(default_service) if default_service in services else 0
        service = st.sidebar.selectbox("Service", services, index=service_index)
        out = out[out["Service"].astype(str) == service]
    return out.copy()


def render_metrics(run: RunInfo, scored: pd.DataFrame, threshold: float) -> None:
    dynamic = recompute_threshold_metrics(scored, run.metrics.get("evaluation_filter")) or {}
    latest = scored.sort_values("timestamp").iloc[-1] if "timestamp" in scored.columns and not scored.empty else None
    current_probability = _safe_float(latest["p_alerta"]) if latest is not None else None
    decision = "Avisa" if latest is not None and int(latest.get("y_pred", 0)) == 1 else "No avisa"

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Probabilidad actual", metric_text(current_probability * 100 if current_probability is not None else None, 1) + "%")
    col2.metric("Threshold", f"{threshold * 100:.1f}%")
    col3.metric("Decisión actual", decision)
    col4.metric("Precision", metric_text(dynamic.get("precision")))
    col5.metric("Recall", metric_text(dynamic.get("recall")))
    col6.metric("F1", metric_text(dynamic.get("f1")))


def build_timeline(scored: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" not in scored.columns:
        return pd.DataFrame()
    base = scored.dropna(subset=["timestamp", "p_alerta"]).copy()
    if base.empty:
        return pd.DataFrame()
    columns = ["timestamp", "p_alerta", "y_pred", "prediction_result"]
    if TARGET_COLUMN in base.columns:
        columns.append(TARGET_COLUMN)
    return base[columns].sort_values("timestamp")


def relevant_moments(scored: pd.DataFrame) -> pd.DataFrame:
    if "prediction_result" not in scored.columns:
        return scored.head(0).copy()
    relevant = scored[scored["prediction_result"].isin(["Acierto", "Falso positivo", "No detectada"])].copy()
    if relevant.empty:
        return relevant
    return relevant.sort_values(["timestamp", "p_alerta"], ascending=[False, False])


def build_timeline_figure(timeline: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=threshold * 100, fillcolor="rgba(34, 197, 94, 0.08)", line_width=0)
    fig.add_hrect(y0=threshold * 100, y1=100, fillcolor="rgba(248, 113, 113, 0.12)", line_width=0)
    fig.add_trace(
        go.Scatter(
            x=timeline["timestamp"],
            y=timeline["p_alerta"] * 100,
            mode="lines",
            name="Probabilidad estimada de alerta en 30m",
            line=dict(color="#38BDF8", width=3.5),
            hovertemplate="%{x}<br>p_alerta=%{y:.1f}%<extra></extra>",
        )
    )

    marker_specs = {
        "Acierto": ("#22C55E", "circle", "Acierto: avisó y ocurrió alerta"),
        "Falso positivo": ("#F59E0B", "diamond", "Falso positivo: avisó y no ocurrió alerta"),
        "No detectada": ("#EF4444", "x", "No detectada: ocurrió alerta sin aviso"),
    }
    for result, (color, symbol, label) in marker_specs.items():
        rows = timeline[timeline["prediction_result"] == result]
        if rows.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=rows["timestamp"],
                y=rows["p_alerta"] * 100,
                mode="markers",
                name=label,
                marker=dict(color=color, size=10, symbol=symbol, line=dict(color="#0B1020", width=1.5)),
                hovertemplate="%{x}<br>%{y:.1f}%<extra>" + label + "</extra>",
            )
        )

    fig.add_hline(
        y=threshold * 100,
        line_dash="dash",
        line_color="#F87171",
        annotation_text="threshold: desde aquí el modelo avisa",
        annotation_font_color="#FCA5A5",
        annotation_position="top left",
    )
    fig.update_layout(
        height=420,
        paper_bgcolor="#0B1020",
        plot_bgcolor="#0B1020",
        font=dict(color="#E5E7EB"),
        yaxis=dict(
            title=dict(text="Probabilidad estimada de alerta en 30m (%)", font=dict(color="#E5E7EB")),
            range=[0, 105],
            gridcolor="rgba(148, 163, 184, 0.20)",
            zerolinecolor="rgba(148, 163, 184, 0.35)",
            tickfont=dict(color="#CBD5E1"),
        ),
        xaxis=dict(
            title=dict(text="Tiempo", font=dict(color="#E5E7EB")),
            gridcolor="rgba(148, 163, 184, 0.12)",
            tickfont=dict(color="#CBD5E1"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=0,
            bgcolor="rgba(11, 16, 32, 0)",
            font=dict(color="#E5E7EB"),
        ),
        margin=dict(l=20, r=20, t=95, b=20),
    )
    return fig


def render_timeline(scored: pd.DataFrame, threshold: float) -> None:
    timeline = build_timeline(scored)
    if timeline.empty:
        st.info("No hay datos temporales para pintar la probabilidad.")
        return

    st.plotly_chart(build_timeline_figure(timeline, threshold), width="stretch")



def main() -> None:
    st.title("Demo de scoring de alertas")
    st.caption("VERSION PUBLICA SINTETICA - alertas-tfg-poc")
    st.caption("Para un Host/Service actualmente sano, el modelo estima si habrá alerta en los próximos 30 minutos.")

    runs = load_runs()
    if not runs:
        st.error(f"No hay runs completos en {RUNS_ROOT.relative_to(REPO_ROOT)}.")
        return

    st.sidebar.header("Filtros")
    run, threshold = select_run(runs)

    predictions = load_predictions(str(run.run_dir / "predictions.csv"))
    if "p_alerta" not in predictions.columns:
        st.error("El predictions.csv seleccionado no tiene columna p_alerta.")
        return

    scored = apply_threshold_view(predictions, threshold)
    display_scored = filter_for_metrics(scored, run.metrics.get("evaluation_filter"))
    scoped = filter_scope(display_scored)
    if scoped.empty:
        st.warning("La selección no tiene filas. Se muestra el conjunto completo.")
        scoped = scored

    render_metrics(run, display_scored, threshold)

    st.subheader("Cómo leer la gráfica")
    st.markdown(
        "- El modelo mira este servicio sólo cuando ahora está OK.\n"
        "- Si `p_alerta >= threshold`, la demo lo cuenta como aviso.\n"
        "- El target real indica si hubo alerta en los próximos 30 minutos."
    )

    st.subheader("Evolución temporal")
    render_timeline(scoped, threshold)

    st.subheader("Momentos relevantes")
    columns = [
        column
        for column in ["timestamp", "Host", "Service", "p_alerta", "y_pred", TARGET_COLUMN, "prediction_result"]
        if column in scoped.columns
    ]
    moments = relevant_moments(scoped)
    st.dataframe(moments[columns].head(200), width="stretch", hide_index=True)


