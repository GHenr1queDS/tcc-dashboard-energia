from __future__ import annotations

import json
import re
import sys
import unicodedata
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from tcc_energia.dashboard_utils import (
    cluster_display_labels,
    format_quality_datetime,
    humanize_quality_text,
    quality_column_label,
    quality_dataset_label,
    sample_valid_regimes,
    summarize_nuclear_by_semester,
    summarize_interchange_behavior,
)
from tcc_energia.cluster_projection import project_regimes_pca
from tcc_energia.chart_palettes import CHART_PALETTES, apply_chart_palette
from tcc_energia.interchange import add_interchange_deviation
from tcc_energia.cluster_radar import centroid_radar_profile

ROOT = Path(__file__).parent
DATA = ROOT / "dados_locais"
ARTIFACTS = DATA / "artefatos"
GENERATION = ("Eólica", "Hidroelétrica", "Nuclear", "Solar", "Térmica")

st.set_page_config(page_title="Inteligência Operacional ONS", page_icon="⚡", layout="wide")


@st.cache_data(ttl=300)
def load_data() -> dict[str, object]:
    required = {
        "macro": DATA / "matriz_macro.csv",
        "micro": DATA / "matriz_micro.csv",
        "metrics": ARTIFACTS / "metricas_previsao.csv",
        "backtest": ARTIFACTS / "backtest_previsao.csv",
        "future": ARTIFACTS / "previsao_24h.csv",
        "importance": ARTIFACTS / "importancia_variaveis.csv",
        "cluster_validation": ARTIFACTS / "validacao_clusters.csv",
        "centroids": ARTIFACTS / "centroides_clusters.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("\n".join(missing))
    loaded = {name: pd.read_csv(path) for name, path in required.items()}
    # Mantém as descrições históricas para auditoria e apresenta rótulos neutros.
    for name in ("micro", "centroids"):
        if "cluster_id" in loaded[name]:
            loaded[name]["regime_operacional_original"] = loaded[name]["regime_operacional"]
            loaded[name]["regime_operacional"] = cluster_display_labels(loaded[name]["cluster_id"])
    for column in (
        "importacao_mw",
        "exportacao_mw",
        "saldo_intercambio_mw",
        "importacao_programada_mw",
        "exportacao_programada_mw",
        "saldo_intercambio_programado_mw",
        "desvio_intercambio_mw",
    ):
        if column not in loaded["micro"]:
            loaded["micro"][column] = np.nan
    for name in ("macro", "micro", "backtest", "future"):
        loaded[name]["din_instante"] = pd.to_datetime(loaded[name]["din_instante"], errors="coerce")
    loaded["micro"] = add_interchange_deviation(loaded["micro"])
    for name in ("quality", "manifest", "model_metadata"):
        path = (
            ARTIFACTS
            / {
                "quality": "qualidade_dados.json",
                "manifest": "manifesto_fontes.json",
                "model_metadata": "metadados_modelos.json",
            }[name]
        )
        loaded[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return loaded


@st.cache_data(ttl=300)
def cluster_projection(region: pd.DataFrame, centroids: pd.DataFrame, features: list[str]):
    return project_regimes_pca(region, centroids, features)


def br_number(value: float, decimals: int = 1) -> str:
    if pd.isna(value):
        return "N/D"
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def csv_download(label: str, frame: pd.DataFrame, filename: str) -> None:
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv")


def themed_figure(figure: go.Figure) -> go.Figure:
    """Aplica explicitamente o tema global antes de enviar a figura ao Streamlit."""
    if light_mode:
        figure.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font={"color": "#111111"},
            title_font={"color": "#111111"},
            legend={
                "font": {"color": "#111111"},
                "title": {"font": {"color": "#111111"}},
                "bgcolor": "rgba(255,255,255,0.9)",
            },
        )
        figure.update_xaxes(
            color="#111111",
            gridcolor="#D9D9D9",
            linecolor="#555555",
            zerolinecolor="#B8B8B8",
        )
        figure.update_yaxes(
            color="#111111",
            gridcolor="#D9D9D9",
            linecolor="#555555",
            zerolinecolor="#B8B8B8",
        )
        if any(trace.type == "scatterpolar" for trace in figure.data):
            figure.update_polars(
                bgcolor="#FFFFFF",
                radialaxis={"color": "#111111", "gridcolor": "#D9D9D9", "linecolor": "#555555"},
                angularaxis={"color": "#111111", "gridcolor": "#D9D9D9", "linecolor": "#555555"},
            )
    return figure


def show_chart(figure: go.Figure, *, container=None, **kwargs) -> None:
    """Padroniza legibilidade e exportação das figuras do painel."""
    apply_chart_palette(figure, selected_palette, light_mode=light_mode)
    is_table = any(trace.type == "table" for trace in figure.data)
    title = re.sub(r"<[^>]+>", " ", figure.layout.title.text or "grafico")
    title = title.split("Período:")[0].strip()
    filename = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    filename = re.sub(r"[^a-z0-9]+", "_", filename.lower()).strip("_")
    names = {
        "Últimas duas semanas do backtesting": "backtesting_previsao",
        "Importância das variáveis no Random Forest final": "importancia_variaveis",
        "Seleção do número de clusters": "selecao_numero_clusters",
        "Regimes no espaço carga × CMO": "regimes_operacionais",
        "Percentual de ausências relevantes": "ausencias_dados",
    }
    filename = names.get(title, filename)
    if title.startswith("Previsão das próximas 24 horas"):
        filename = "previsao_24h"
    export_height = 800
    if is_table:
        export_height = int(figure.layout.height or 350)
    elif light_mode:
        figure.update_layout(
            font={"size": 20},
            title_font={"size": 26},
            legend_font={"size": 18},
        )
        figure.update_xaxes(title_font={"size": 22}, tickfont={"size": 18}, automargin=True)
        figure.update_yaxes(title_font={"size": 22}, tickfont={"size": 18}, automargin=True)
        horizontal_bars = [
            trace for trace in figure.data if trace.type == "bar" and trace.orientation == "h"
        ]
        if horizontal_bars:
            export_height = max(800, 220 + 40 * max(len(trace.y) for trace in horizontal_bars))
    config = dict(kwargs.pop("config", {}))
    export = {
        "format": "png",
        "filename": filename,
        "width": 1200,
        "height": export_height,
        "scale": 2,
    }
    export.update(config.pop("toImageButtonOptions", {}))
    config.update(displaylogo=False, toImageButtonOptions=export)
    (container if container is not None else st).plotly_chart(figure, config=config, **kwargs)


try:
    data = load_data()
except FileNotFoundError as error:
    st.error("Os artefatos analíticos ainda não foram gerados.")
    st.code(".venv\\Scripts\\python.exe 2_processador.py --reuse-existing")
    st.caption(f"Arquivos ausentes:\n{error}")
    st.stop()

macro: pd.DataFrame = data["macro"]
micro: pd.DataFrame = data["micro"]
subsystems = sorted(micro["id_subsistema"].dropna().astype(str).unique())

st.sidebar.title("⚡ Controle operacional")


def remember_theme() -> None:
    # O endereço é preservado pelo navegador ao recarregar a página.
    st.query_params["tema"] = "claro" if st.session_state["tema_claro"] else "escuro"


light_mode = st.sidebar.toggle(
    "Tema claro",
    value=st.query_params.get("tema", "escuro") == "claro",
    key="tema_claro",
    on_change=remember_theme,
    help="Usa fundo branco e cores adequadas para apresentação e exportação de figuras.",
)
pio.templates.default = "plotly_white" if light_mode else "plotly"
chart_theme = None if light_mode else "streamlit"


def remember_palette() -> None:
    st.query_params["paleta"] = st.session_state["paleta_graficos"]


palette_options = list(CHART_PALETTES)
saved_palette = st.query_params.get("paleta", "Padrão")
selected_palette = st.sidebar.selectbox(
    "Paleta dos gráficos",
    palette_options,
    index=palette_options.index(saved_palette) if saved_palette in palette_options else 0,
    key="paleta_graficos",
    on_change=remember_palette,
)
px.defaults.color_discrete_sequence = list(CHART_PALETTES[selected_palette])
if light_mode:
    st.markdown(
        """
        <style>
        html, body, .stApp, .stApp * {
            scrollbar-color: #64748b #e5e7eb;
            scrollbar-width: auto;
        }
        [data-testid="stMain"] {
            overflow-y: scroll !important;
            scrollbar-gutter: stable;
        }
        html::-webkit-scrollbar,
        body::-webkit-scrollbar,
        .stApp *::-webkit-scrollbar {
            width: 14px;
            height: 14px;
        }
        html::-webkit-scrollbar-track,
        body::-webkit-scrollbar-track,
        .stApp *::-webkit-scrollbar-track {
            background: #e5e7eb;
        }
        html::-webkit-scrollbar-thumb,
        body::-webkit-scrollbar-thumb,
        .stApp *::-webkit-scrollbar-thumb {
            background: #64748b;
            border: 2px solid #e5e7eb;
            border-radius: 8px;
        }
        html::-webkit-scrollbar-thumb:hover,
        body::-webkit-scrollbar-thumb:hover,
        .stApp *::-webkit-scrollbar-thumb:hover {
            background: #475569;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #ffffff !important;
            color: #111111 !important;
        }
        [data-testid="stSidebar"] > div:first-child {
            background-color: #f3f4f6 !important;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"] {
            color: #111111 !important;
        }
        [data-baseweb="tab-list"] {
            background-color: #ffffff !important;
        }
        [data-baseweb="tab"] {
            color: #222222 !important;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-testid="stDateInput"] input,
        [data-testid="stNumberInput"] input {
            background-color: #ffffff !important;
            color: #111111 !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #d1d5db;
        }
        [data-testid="stExpander"] details {
            background-color: #ffffff !important;
            border-color: #d1d5db !important;
        }
        [data-testid="stExpander"] summary {
            background-color: #f3f4f6 !important;
            color: #111111 !important;
        }
        [data-testid="stExpander"] summary * {
            color: #111111 !important;
        }
        [data-testid="stExpander"] summary:hover {
            background-color: #e5e7eb !important;
        }
        [data-testid="stExpander"] summary:focus-visible {
            outline: 2px solid #2563eb !important;
            outline-offset: 2px;
        }
        [data-testid="stDownloadButton"] button,
        [data-testid="stButton"] button {
            background-color: #f3f4f6 !important;
            color: #111111 !important;
            border: 1px solid #9ca3af !important;
        }
        [data-testid="stDownloadButton"] button:hover,
        [data-testid="stButton"] button:hover {
            background-color: #e5e7eb !important;
            color: #111111 !important;
            border-color: #4b5563 !important;
        }
        [data-testid="stDownloadButton"] button:focus-visible,
        [data-testid="stButton"] button:focus-visible {
            outline: 2px solid #2563eb !important;
            outline-offset: 2px;
        }
        .tcc-light-table {
            overflow-x: auto;
            border: 1px solid #d1d5db;
            border-radius: 6px;
            margin-bottom: 1rem;
        }
        .tcc-light-table table {
            width: 100%;
            border-collapse: collapse;
            background-color: #ffffff;
            color: #111111;
            font-size: 0.9rem;
        }
        .tcc-light-table th {
            background-color: #f3f4f6;
            color: #111111;
            text-align: left;
            padding: 0.55rem 0.65rem;
            border-bottom: 1px solid #cbd5e1;
        }
        .tcc-light-table td {
            background-color: #ffffff;
            color: #111111;
            padding: 0.5rem 0.65rem;
            border-bottom: 1px solid #e5e7eb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
subsystem = st.sidebar.selectbox(
    "Subsistema", subsystems, index=subsystems.index("SE") if "SE" in subsystems else 0
)
region = micro[micro["id_subsistema"].astype(str) == subsystem].copy()
region_macro = macro[macro["id_subsistema"].astype(str) == subsystem].copy()
min_date, max_date = region["din_instante"].dt.date.min(), region["din_instante"].dt.date.max()
period = st.sidebar.date_input(
    "Período de análise",
    value=(max(min_date, max_date - timedelta(days=30)), max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(period, (tuple, list)):
    if len(period) != 2:
        st.info("Selecione a data final para concluir o período de análise.")
        st.stop()
    start_date, end_date = period
else:
    if period is None:
        st.info("Selecione as datas inicial e final do período de análise.")
        st.stop()
    start_date = end_date = period
filtered = region[region["din_instante"].dt.date.between(start_date, end_date)].copy()

load_alert = st.sidebar.slider("Alerta de fator de carga", 0.70, 1.00, 0.90, 0.01)
ramp_alert = st.sidebar.slider("Alerta de rampa |%/h|", 1.0, 20.0, 5.0, 0.5)
cmo_alert = st.sidebar.number_input("Alerta de CMO (R$/MWh)", min_value=0.0, value=150.0, step=10.0)

st.title("Painel de Inteligência Operacional do SIN")
st.caption("Dados abertos do ONS")

latest = region["din_instante"].max()
alerts = filtered[
    (
        filtered.get("fator_carga_observado", pd.Series(index=filtered.index, dtype=float))
        >= load_alert
    )
    | (
        filtered.get("rampa_carga_pct_h", pd.Series(index=filtered.index, dtype=float)).abs()
        >= ramp_alert
    )
    | (filtered["val_cmo"] >= cmo_alert)
    | filtered.get("anomalia_operacional", pd.Series(False, index=filtered.index)).fillna(False)
]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Último dado horário", latest.strftime("%d/%m/%Y %H:%M"))
c2.metric("Pico no período", f"{br_number(filtered['val_cargaenergiahomwmed'].max(), 0)} MW")
c3.metric("CMO máximo", f"R$ {br_number(filtered['val_cmo'].max(), 2)}/MWh")
c4.metric("Ocorrências de alerta", f"{len(alerts):,}".replace(",", "."))

active_section = st.radio(
    "Área de análise",
    [
        "Visão sistêmica",
        "Operação elétrica",
        "Previsão D+1",
        "Regimes operacionais",
        "Qualidade e origem",
    ],
    key="dashboard_active_tab",
    horizontal=True,
    label_visibility="collapsed",
)

if active_section == "Visão sistêmica":
    st.subheader("Comparação entre subsistemas")
    comparison_source = micro[micro["din_instante"].dt.date.between(start_date, end_date)].copy()
    comparison = (
        comparison_source.groupby("id_subsistema")
        .agg(
            carga_media_mw=("val_cargaenergiahomwmed", "mean"),
            pico_carga_mw=("val_cargaenergiahomwmed", "max"),
            cmo_medio_rs_mwh=("val_cmo", "mean"),
            cmo_maximo_rs_mwh=("val_cmo", "max"),
        )
        .reset_index()
    )
    exchange_behavior = summarize_interchange_behavior(comparison_source)
    if not exchange_behavior.empty:
        comparison = comparison.merge(exchange_behavior, on="id_subsistema", how="left")
    else:
        comparison["saldo_intercambio_medio_mw"] = np.nan
    left, right = st.columns(2)
    show_chart(
        themed_figure(
            px.bar(
                comparison,
                x="id_subsistema",
                y="pico_carga_mw",
                title="Pico de carga por subsistema",
                labels={"pico_carga_mw": "MW", "id_subsistema": "Subsistema"},
            )
        ),
        container=left,
        width="stretch",
        theme=chart_theme,
    )
    show_chart(
        themed_figure(
            px.bar(
                comparison,
                x="id_subsistema",
                y="cmo_medio_rs_mwh",
                title="CMO médio por subsistema",
                labels={"cmo_medio_rs_mwh": "R$/MWh", "id_subsistema": "Subsistema"},
            )
        ),
        container=right,
        width="stretch",
        theme=chart_theme,
    )
    if comparison["saldo_intercambio_medio_mw"].notna().any():
        interchange_fig = px.bar(
            comparison,
            x="id_subsistema",
            y="saldo_intercambio_medio_mw",
            color="saldo_intercambio_medio_mw",
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            title="Saldo médio de intercâmbio por subsistema",
            labels={"saldo_intercambio_medio_mw": "Saldo (MW)", "id_subsistema": "Subsistema"},
        )
        if light_mode:
            interchange_fig.update_layout(
                title={
                    "text": (
                        "Saldo médio de intercâmbio por subsistema"
                        f"<br><sup>Período: {start_date:%d/%m/%Y} a {end_date:%d/%m/%Y}</sup>"
                    ),
                    "font": {"size": 26},
                },
                font={"size": 20},
                margin={"t": 110, "r": 45, "b": 85, "l": 110},
                coloraxis_showscale=False,
            )
            interchange_fig.update_xaxes(title_font={"size": 22}, tickfont={"size": 21})
            interchange_fig.update_yaxes(title_font={"size": 22}, tickfont={"size": 20})
            interchange_fig.update_traces(
                texttemplate="%{y:,.1f} MW",
                textposition="outside",
                textfont={"size": 20},
                cliponaxis=False,
            )
        show_chart(
            themed_figure(interchange_fig),
            width="stretch",
            theme=chart_theme,
            config={
                "displaylogo": False,
                "toImageButtonOptions": {
                    "format": "png",
                    "filename": "intercambio_subsistemas",
                    "width": 1200,
                    "height": 800,
                    "scale": 2,
                },
            },
        )
        st.caption("Saldo positivo: importação líquida. Saldo negativo: exportação líquida.")
        st.subheader("Predominância do intercâmbio no período")
        behavior_table = comparison[
            [
                "id_subsistema",
                "saldo_intercambio_medio_mw",
                "saldo_intercambio_mediano_mw",
                "horas_importadoras_pct",
                "horas_exportadoras_pct",
                "comportamento",
            ]
        ].rename(
            columns={
                "id_subsistema": "Subsistema",
                "saldo_intercambio_medio_mw": "Saldo médio (MW)",
                "saldo_intercambio_mediano_mw": "Saldo mediano (MW)",
                "horas_importadoras_pct": "Horas importadoras (%)",
                "horas_exportadoras_pct": "Horas exportadoras (%)",
                "comportamento": "Comportamento",
            }
        )
        behavior_style = behavior_table.style.format(
            {
                "Saldo médio (MW)": "{:.1f}",
                "Saldo mediano (MW)": "{:.1f}",
                "Horas importadoras (%)": "{:.1f}%",
                "Horas exportadoras (%)": "{:.1f}%",
            }
        )
        if light_mode:
            behavior_html = behavior_style.hide(axis="index").to_html()
            st.markdown(
                f'<div class="tcc-light-table">{behavior_html}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.dataframe(
                behavior_style,
                width="stretch",
                hide_index=True,
            )
        st.caption(
            "Regra do trabalho: sentido predominante em pelo menos 60% das horas; nos demais casos, alternante."
        )
    st.subheader(f"Evolução diária ({subsystem})")
    daily = (
        filtered.set_index("din_instante")
        .resample("1D")
        .agg(carga_media_mw=("val_cargaenergiahomwmed", "mean"), cmo_medio=("val_cmo", "mean"))
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["din_instante"], y=daily["carga_media_mw"], name="Carga média (MW)", yaxis="y"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["din_instante"], y=daily["cmo_medio"], name="CMO médio (R$/MWh)", yaxis="y2"
        )
    )
    fig.update_layout(
        yaxis={"title": "Carga (MW)"},
        yaxis2={"title": "CMO (R$/MWh)", "overlaying": "y", "side": "right"},
        hovermode="x unified",
    )
    show_chart(themed_figure(fig), width="stretch", theme=chart_theme)
    nuclear_semesters = summarize_nuclear_by_semester(region)
    if subsystem == "SE" and not nuclear_semesters.empty:
        st.subheader("Potência nuclear média horária por semestre (SE/CO)")
        nuclear_period_start = nuclear_semesters["inicio"].min()
        nuclear_period_end = nuclear_semesters["fim"].max()
        st.caption(f"Período: {nuclear_period_start:%d/%m/%Y} a {nuclear_period_end:%d/%m/%Y}")
        nuclear_fig = px.bar(
            nuclear_semesters,
            x="periodo",
            y="potencia_media_mw",
            color="situação",
            text="potencia_media_mw",
            color_discrete_map={"Semestre completo": "#7DBDE8", "Período parcial": "#F0A35E"},
            labels={
                "periodo": "Semestre",
                "potencia_media_mw": "Potência média horária (MW)",
                "situação": "Cobertura",
                "horas_validas": "Horas válidas",
                "participacao_media_pct": "Participação média (%)",
            },
            hover_data={
                "horas_validas": True,
                "participacao_media_pct": ":.2f",
                "energia_gwh": ":.1f",
                "potencia_media_mw": ":.1f",
                "situação": False,
            },
            template="plotly_white" if light_mode else "plotly",
        )
        nuclear_y_max = float(nuclear_semesters["potencia_media_mw"].max()) * 1.15
        nuclear_fig.update_traces(
            texttemplate="%{text:,.1f} MW",
            textposition="outside",
            cliponaxis=False,
            textfont={"size": 20, "color": "#111111"} if light_mode else None,
        )
        nuclear_fig.update_layout(
            title_text="",
            yaxis={
                "range": [0, nuclear_y_max],
                "title_font": {"color": "#111111", "size": 22} if light_mode else None,
                "tickfont": {"color": "#111111", "size": 18} if light_mode else None,
                "gridcolor": "#D9D9D9" if light_mode else None,
                "linecolor": "#444444" if light_mode else None,
            },
            xaxis={
                "title_font": {"color": "#111111", "size": 22} if light_mode else None,
                "tickfont": {"color": "#111111", "size": 18} if light_mode else None,
                "linecolor": "#444444" if light_mode else None,
            },
            legend_title_text="Cobertura",
            margin={"t": 70, "r": 45, "b": 90, "l": 105},
            paper_bgcolor="white" if light_mode else None,
            plot_bgcolor="white" if light_mode else None,
            font={"color": "#111111", "size": 18} if light_mode else None,
            title_font={"color": "#111111", "size": 28} if light_mode else None,
            legend=(
                {
                    "font": {"color": "#111111", "size": 18},
                    "title": {"font": {"color": "#111111", "size": 19}},
                    "bgcolor": "rgba(255,255,255,0.9)",
                    "orientation": "h",
                    "x": 0.5,
                    "xanchor": "center",
                    "y": 1.01,
                    "yanchor": "bottom",
                }
                if light_mode
                else None
            ),
        )
        show_chart(
            themed_figure(nuclear_fig),
            width="stretch",
            theme=chart_theme,
            config={
                "displaylogo": False,
                "toImageButtonOptions": {
                    "format": "png",
                    "filename": "geracao_nuclear_semestral",
                    "width": 1200,
                    "height": 800,
                    "scale": 2,
                },
            },
        )
        latest_nuclear_period = nuclear_semesters.iloc[-1]
        if not latest_nuclear_period["periodo_completo"]:
            st.caption(
                "O último período é parcial: "
                f"{latest_nuclear_period['inicio']:%d/%m/%Y} a {latest_nuclear_period['fim']:%d/%m/%Y %H:%M}. "
                "A barra representa a média das horas disponíveis e não o resultado de um semestre completo."
            )
    csv_download("Baixar comparação em CSV", comparison, "comparacao_subsistemas.csv")

if active_section == "Operação elétrica":
    selected_day = st.date_input(
        "Dia operacional",
        value=max_date,
        min_value=min_date,
        max_value=max_date,
        key="operation_day",
    )
    day = region[region["din_instante"].dt.date == selected_day].copy()
    if day.empty:
        st.warning("Não há dados para a data selecionada.")
    else:
        energy_mwh = day["val_cargaenergiahomwmed"].sum()
        peak_row = day.loc[day["val_cargaenergiahomwmed"].idxmax()]
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Energia requerida no dia", f"{br_number(energy_mwh, 0)} MWh")
        o2.metric(
            "Ponta de carga",
            f"{br_number(peak_row['val_cargaenergiahomwmed'], 0)} MW",
            peak_row["din_instante"].strftime("%H:%M"),
        )
        daily_load_factor = (
            day["val_cargaenergiahomwmed"].mean() / day["val_cargaenergiahomwmed"].max()
        )
        o3.metric("Fator de carga diário", f"{br_number(daily_load_factor * 100, 1)}%")
        o4.metric(
            "Maior rampa",
            f"{br_number(day.get('rampa_carga_mw_h', pd.Series([np.nan])).abs().max(), 0)} MW/h",
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=day["din_instante"],
                y=day["val_cargaenergiahomwmed"],
                fill="tozeroy",
                name="Carga",
            )
        )
        fig.update_layout(
            title="Curva de carga horária",
            xaxis_title="Hora",
            yaxis_title="MW",
            hovermode="x unified",
        )
        show_chart(themed_figure(fig), width="stretch", theme=chart_theme)
        show_chart(
            themed_figure(
                px.line(
                    day,
                    x="din_instante",
                    y="val_cmo",
                    title="CMO semi-horário associado à hora",
                    labels={"din_instante": "Hora", "val_cmo": "R$/MWh"},
                    line_shape="hv",
                )
            ),
            width="stretch",
            theme=chart_theme,
        )
        available_generation = [
            column for column in GENERATION if column in day and day[column].notna().any()
        ]
        if (
            available_generation
            and day[available_generation].sum(axis=1, min_count=1).notna().any()
        ):
            show_chart(
                themed_figure(
                    px.area(
                        day,
                        x="din_instante",
                        y=available_generation,
                        title="Composição da geração",
                        labels={
                            "value": "Geração (MW)",
                            "variable": "Fonte",
                            "din_instante": "Hora",
                        },
                    )
                ),
                width="stretch",
                theme=chart_theme,
            )
            if (
                "balanco_geracao_intercambio_carga_mw" in day
                and day["balanco_geracao_intercambio_carga_mw"].notna().any()
            ):
                show_chart(
                    themed_figure(
                        px.line(
                            day,
                            x="din_instante",
                            y="balanco_geracao_intercambio_carga_mw",
                            title="Balanço geração + intercâmbio − carga",
                            labels={
                                "balanco_geracao_intercambio_carga_mw": "Balanço aproximado (MW)",
                                "din_instante": "Hora",
                            },
                        )
                    ),
                    width="stretch",
                    theme=chart_theme,
                )
                st.caption(
                    "Balanço aproximado, com intercâmbio e sem todas as perdas. Não representa margem de reserva."
                )
            elif "balanco_geracao_carga_proxy_mw" in day:
                st.caption(
                    "A diferença entre geração e carga é parcial porque o intercâmbio não está disponível nesta matriz. O resultado não representa margem de reserva."
                )
        else:
            st.info(
                "Geração por fonte indisponível para o dia. O painel não converte ausência em geração zero."
            )
        if "saldo_intercambio_mw" in day and day["saldo_intercambio_mw"].notna().any():
            st.subheader("Intercâmbio do subsistema")
            exchange_cols = st.columns(3)
            exchange_cols[0].metric(
                "Importação média", f"{br_number(day['importacao_mw'].mean(), 0)} MW"
            )
            exchange_cols[1].metric(
                "Exportação média", f"{br_number(day['exportacao_mw'].mean(), 0)} MW"
            )
            exchange_cols[2].metric(
                "Saldo médio", f"{br_number(day['saldo_intercambio_mw'].mean(), 0)} MW"
            )
            exchange_chart = day.melt(
                id_vars=["din_instante"],
                value_vars=["importacao_mw", "exportacao_mw", "saldo_intercambio_mw"],
                var_name="Grandeza",
                value_name="MW",
            )
            exchange_chart["Grandeza"] = exchange_chart["Grandeza"].replace(
                {
                    "importacao_mw": "Importação",
                    "exportacao_mw": "Exportação",
                    "saldo_intercambio_mw": "Saldo de intercâmbio",
                }
            )
            exchange_fig = px.line(
                exchange_chart,
                x="din_instante",
                y="MW",
                color="Grandeza",
                labels={"din_instante": "Data e hora"},
                title="Importação, exportação e saldo verificados",
            )
            exchange_fig.update_layout(legend_title_text="")
            show_chart(themed_figure(exchange_fig), width="stretch", theme=chart_theme)
            st.subheader("Comparação com o intercâmbio programado")
            programmed = day["saldo_intercambio_programado_mw"].notna()
            if programmed.any():
                valid = day["desvio_intercambio_pct"].notna()
                summary = st.columns(3)
                summary[0].metric(
                    "Desvio absoluto médio",
                    f"{br_number(day['desvio_intercambio_mw'].abs().mean(), 1)} MW",
                )
                summary[1].metric(
                    "Desvio absoluto médio relativo",
                    (
                        f"{br_number(day['desvio_intercambio_pct'].abs().mean(), 1)}%"
                        if valid.any()
                        else "N/D"
                    ),
                )
                summary[2].metric("Horas com percentual válido", f"{int(valid.sum())}/{len(day)}")
                comparison = day.melt(
                    id_vars="din_instante",
                    value_vars=["saldo_intercambio_mw", "saldo_intercambio_programado_mw"],
                    var_name="Série",
                    value_name="Saldo (MW)",
                )
                comparison["Série"] = comparison["Série"].replace(
                    {
                        "saldo_intercambio_mw": "Saldo verificado",
                        "saldo_intercambio_programado_mw": "Saldo programado",
                    }
                )
                comparison_fig = px.line(
                    comparison,
                    x="din_instante",
                    y="Saldo (MW)",
                    color="Série",
                    title="Saldo verificado e programado",
                    labels={"din_instante": "Hora"},
                )
                comparison_fig.update_layout(legend_title_text="")
                show_chart(themed_figure(comparison_fig), width="stretch", theme=chart_theme)
                if valid.any():
                    deviation_fig = px.bar(
                        day,
                        x="din_instante",
                        y="desvio_intercambio_pct",
                        labels={
                            "din_instante": "Hora",
                            "desvio_intercambio_pct": "Desvio (%)",
                            "desvio_intercambio_mw": "Desvio (MW)",
                        },
                        title="Desvio relativo do saldo de intercâmbio",
                    )
                    deviation_fig.update_traces(
                        customdata=np.column_stack(
                            [
                                day["din_instante"].dt.strftime("%d/%m/%Y %H:%M"),
                                day["desvio_intercambio_pct"].map(
                                    lambda value: br_number(value, 2)
                                ),
                                day["desvio_intercambio_mw"].map(lambda value: br_number(value, 1)),
                            ]
                        ),
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            "Desvio relativo: %{customdata[1]}%<br>"
                            "Desvio: %{customdata[2]} MW<extra></extra>"
                        ),
                    )
                    deviation_fig.update_xaxes(tickformat="%H:%M", hoverformat="%d/%m/%Y %H:%M")
                    deviation_fig.update_layout(hoverlabel={"align": "left", "font_size": 15})
                    deviation_fig.add_hline(y=0, line_color="#777777")
                    show_chart(themed_figure(deviation_fig), width="stretch", theme=chart_theme)
                st.caption(
                    "Desvio = verificado − programado. Percentual: desvio dividido pelo módulo do programado. "
                    "Programação zero ou ausente: percentual indisponível. Bases próximas de zero ampliam o percentual."
                )
                export = day[
                    [
                        "din_instante",
                        "saldo_intercambio_mw",
                        "saldo_intercambio_programado_mw",
                        "desvio_intercambio_mw",
                        "desvio_intercambio_pct",
                    ]
                ].rename(
                    columns={
                        "din_instante": "Data e hora",
                        "saldo_intercambio_mw": "Saldo verificado (MW)",
                        "saldo_intercambio_programado_mw": "Saldo programado (MW)",
                        "desvio_intercambio_mw": "Desvio (MW)",
                        "desvio_intercambio_pct": "Desvio (%)",
                    }
                )
                csv_download(
                    "Baixar comparação de intercâmbio",
                    export,
                    f"desvio_intercambio_{subsystem}_{selected_day}.csv",
                )
            else:
                st.info("Programação de intercâmbio indisponível para o dia selecionado.")
        else:
            st.info(
                "Intercâmbio indisponível nesta matriz. Refaça a coleta para incorporar o novo conjunto do ONS."
            )
        day_alerts = day[
            (day.get("fator_carga_observado", 0) >= load_alert)
            | (day.get("rampa_carga_pct_h", 0).abs() >= ramp_alert)
            | (day["val_cmo"] >= cmo_alert)
            | day.get("anomalia_operacional", pd.Series(False, index=day.index)).fillna(False)
        ]
        st.subheader("Eventos definidos pelo usuário")
        event_labels = {
            "din_instante": "Data e hora",
            "val_cargaenergiahomwmed": "Carga (MW)",
            "fator_carga_observado": "Carga relativa",
            "rampa_carga_mw_h": "Rampa de carga (MW/h)",
            "rampa_carga_pct_h": "Rampa de carga (%/h)",
            "val_cmo": "CMO (R$/MWh)",
            "escore_anomalia_rampa": "Escore de anomalia da rampa",
            "escore_anomalia_cmo": "Escore de anomalia do CMO",
            "regime_operacional": "Regime operacional",
        }
        events_display = day_alerts[
            [column for column in event_labels if column in day_alerts]
        ].rename(columns=event_labels)
        if "Data e hora" in events_display:
            events_display["Data e hora"] = events_display["Data e hora"].dt.strftime(
                "%d/%m/%Y %H:%M"
            )
        event_formats = {
            name: (lambda value, digits=decimals: br_number(value, digits))
            for name, decimals in {
                "Carga (MW)": 1,
                "Carga relativa": 4,
                "Rampa de carga (MW/h)": 1,
                "Rampa de carga (%/h)": 2,
                "CMO (R$/MWh)": 2,
                "Escore de anomalia da rampa": 3,
                "Escore de anomalia do CMO": 3,
            }.items()
            if name in events_display
        }
        events_style = events_display.style.format(event_formats, escape="html")
        if events_display.empty:
            st.info("Nenhum evento encontrado para o dia e os limites selecionados.")
        elif light_mode:
            st.markdown(
                f'<div class="tcc-light-table">{events_style.hide(axis="index").to_html()}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.dataframe(events_style, width="stretch", hide_index=True)
        csv_download("Baixar dia operacional", day, f"operacao_{subsystem}_{selected_day}.csv")

if active_section == "Previsão D+1":
    metrics = data["metrics"]
    metrics = metrics[metrics["id_subsistema"].astype(str) == subsystem].sort_values("mae_mw")
    st.subheader("Backtesting temporal com janelas expansivas")
    st.caption(
        "Previsão D+1 com dados disponíveis pelo menos 24 horas antes. R²: coeficiente de determinação."
    )
    metrics_display = metrics.rename(
        columns={
            "modelo": "Modelo",
            "mae_mw": "MAE (MW)",
            "rmse_mw": "RMSE (MW)",
            "mape_pct": "MAPE (%)",
            "smape_pct": "sMAPE (%)",
            "r2": "R²",
            "amostras": "Amostras",
            "id_subsistema": "Subsistema",
        }
    )
    metrics_export = metrics_display.copy()
    for column, decimals in (
        ("MAE (MW)", 1),
        ("RMSE (MW)", 1),
        ("MAPE (%)", 2),
        ("sMAPE (%)", 2),
        ("R²", 3),
    ):
        metrics_export[column] = metrics_export[column].map(
            lambda value, places=decimals, name=column: br_number(value, places)
            + ("%" if "(%)" in name else "")
        )
    metrics_figure = go.Figure(
        go.Table(
            columnwidth=[190, 120, 120, 120, 120, 90, 100, 120],
            header={
                "values": [f"<b>{column}</b>" for column in metrics_export.columns],
                "fill_color": "#2F5597" if light_mode else "#31333F",
                "font": {"color": "#FFFFFF", "size": 18},
                "line": {"color": "#A6B0BF" if light_mode else "#555866", "width": 1},
                "align": "center",
                "height": 44,
            },
            cells={
                "values": [metrics_export[column] for column in metrics_export.columns],
                "fill_color": "#FFFFFF" if light_mode else "#0E1117",
                "font": {"color": "#111111" if light_mode else "#FAFAFA", "size": 17},
                "line": {"color": "#A6B0BF" if light_mode else "#555866", "width": 1},
                "align": ["left"] + ["center"] * (len(metrics_export.columns) - 1),
                "height": 42,
            },
        )
    )
    metrics_figure.update_layout(
        title=f"Desempenho dos modelos de previsão ({subsystem})",
        title_font={"size": 24, "color": "#111111" if light_mode else "#FAFAFA"},
        paper_bgcolor="#FFFFFF" if light_mode else "#0E1117",
        margin={"t": 75, "r": 20, "b": 25, "l": 20},
        # Reserva espaço além das linhas para bordas e arredondamento do Plotly.
        height=75 + 44 + 42 * len(metrics_export) + 25 + 24,
    )
    show_chart(
        metrics_figure,
        width="stretch",
        theme=chart_theme,
        config={"toImageButtonOptions": {"filename": "metricas_previsao"}},
    )
    backtest = data["backtest"]
    backtest = (
        backtest[backtest["id_subsistema"].astype(str) == subsystem]
        .sort_values("din_instante")
        .tail(14 * 24)
    )
    chart_data = backtest.melt(
        id_vars=["din_instante"],
        value_vars=[
            c
            for c in (
                "real_mw",
                "Random Forest",
                "Regressão linear",
                "Persistência 24h",
                "Sazonal 168h",
                "Média 24h/168h",
            )
            if c in backtest
        ],
        var_name="série",
        value_name="MW",
    )
    chart_data["série"] = chart_data["série"].replace({"real_mw": "Carga observada"})
    backtest_fig = px.line(
        chart_data,
        x="din_instante",
        y="MW",
        color="série",
        labels={"din_instante": "Data e hora"},
        title="Últimas duas semanas do backtesting",
    )
    backtest_fig.update_layout(legend_title_text="")
    backtest_fig.update_xaxes(tickformat="%d/%m\n%Y", hoverformat="%d/%m/%Y %H:%M")
    show_chart(themed_figure(backtest_fig), width="stretch", theme=chart_theme)
    st.subheader("Autocorrelação dos resíduos")
    acf_rows = []
    for region_id, regional_backtest in data["backtest"].groupby("id_subsistema"):
        fold_correlations = []
        for _, fold_data in regional_backtest.groupby("fold"):
            fold_data = fold_data.sort_values("din_instante").set_index("din_instante")
            residuals = (fold_data["real_mw"] - fold_data["Random Forest"]).asfreq("h")
            fold_correlations.append(
                {
                    lag: residuals.autocorr(lag=lag)
                    for lag in range(1, 49)
                    if len(residuals) > lag + 1
                }
            )
        if fold_correlations:
            mean_correlations = pd.DataFrame(fold_correlations).mean()
            acf_rows.extend(
                {
                    "Subsistema": str(region_id),
                    "Defasagem (h)": int(lag),
                    "Autocorrelação": float(value),
                }
                for lag, value in mean_correlations.items()
                if pd.notna(value)
            )
    acf_data = pd.DataFrame(acf_rows)
    if not acf_data.empty:
        acf_regions = [
            region_id
            for region_id in ("N", "NE", "S", "SE")
            if region_id in acf_data["Subsistema"].values
        ]
        acf_figure = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[
                {"N": "Norte", "NE": "Nordeste", "S": "Sul", "SE": "Sudeste/Centro-Oeste"}[
                    region_id
                ]
                for region_id in acf_regions
            ],
            vertical_spacing=0.20,
            horizontal_spacing=0.14,
        )
        for index, region_id in enumerate(acf_regions):
            row, col = index // 2 + 1, index % 2 + 1
            regional_acf = acf_data[acf_data["Subsistema"] == region_id]
            acf_figure.add_trace(
                go.Bar(
                    x=regional_acf["Defasagem (h)"],
                    y=regional_acf["Autocorrelação"],
                    marker_color="#3282B8",
                    showlegend=False,
                    hovertemplate="Defasagem: %{x} h<br>Autocorrelação: %{y:.3f}<extra></extra>",
                ),
                row=row,
                col=col,
            )
            acf_figure.update_xaxes(title_text="Defasagem (h)", dtick=12, row=row, col=col)
            acf_figure.update_yaxes(title_text="Autocorrelação", range=[-1, 1], row=row, col=col)
            acf_figure.add_hline(y=0, line_color="#888888", line_width=1, row=row, col=col)
        acf_figure.update_layout(
            title="Autocorrelação dos resíduos — Random Forest",
            height=800,
            margin={"t": 100, "b": 80, "l": 90, "r": 45},
        )
        acf_figure.update_annotations(font_size=20)
        show_chart(
            themed_figure(acf_figure),
            width="stretch",
            theme=chart_theme,
            config={
                "toImageButtonOptions": {
                    "filename": "autocorrelacao_residuos",
                    "width": 1400,
                    "height": 1000,
                }
            },
        )
        st.caption(
            "Resíduo = carga observada − previsão. Autocorrelação média das janelas de teste, por subsistema."
        )
        csv_download("Baixar autocorrelação em CSV", acf_data, "autocorrelacao_residuos.csv")
    st.subheader("Resíduos em função da carga prevista")
    residual_data = data["backtest"][
        [
            "din_instante",
            "fold",
            "id_subsistema",
            "real_mw",
            "Random Forest",
        ]
    ].copy()
    residual_data["residuo_mw"] = residual_data["real_mw"] - residual_data["Random Forest"]
    residual_data = residual_data.dropna(subset=["real_mw", "Random Forest", "residuo_mw"])
    if not residual_data.empty:
        residual_regions = [
            region_id
            for region_id in ("N", "NE", "S", "SE")
            if region_id in residual_data["id_subsistema"].astype(str).values
        ]
        residual_figure = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[
                {"N": "Norte", "NE": "Nordeste", "S": "Sul", "SE": "Sudeste/Centro-Oeste"}[
                    region_id
                ]
                for region_id in residual_regions
            ],
            vertical_spacing=0.20,
            horizontal_spacing=0.16,
        )
        for index, region_id in enumerate(residual_regions):
            row, col = index // 2 + 1, index % 2 + 1
            points = residual_data[residual_data["id_subsistema"].astype(str) == region_id]
            residual_figure.add_trace(
                go.Scatter(
                    x=points["Random Forest"],
                    y=points["residuo_mw"],
                    mode="markers",
                    showlegend=False,
                    marker={"color": "#3282B8", "size": 6, "opacity": 0.55},
                    customdata=points[["din_instante", "fold"]].astype(str).to_numpy(),
                    hovertemplate=(
                        "Carga prevista: %{x:,.1f} MW<br>Resíduo: %{y:,.1f} MW"
                        "<br>Instante: %{customdata[0]}<br>Janela: %{customdata[1]}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )
            residual_figure.add_hline(
                y=0,
                line_color="#D64545",
                line_width=2,
                row=row,
                col=col,
            )
            residual_figure.update_xaxes(title_text="Carga prevista (MW)", row=row, col=col)
            residual_figure.update_yaxes(title_text="Resíduo (MW)", row=row, col=col)
        residual_figure.update_layout(
            title="Resíduos versus carga prevista — Random Forest",
            height=800,
            margin={"t": 100, "b": 80, "l": 100, "r": 45},
        )
        residual_figure.update_annotations(font_size=20)
        show_chart(
            themed_figure(residual_figure),
            width="stretch",
            theme=chart_theme,
            config={
                "toImageButtonOptions": {
                    "filename": "residuos_carga_prevista",
                    "width": 1400,
                    "height": 1000,
                }
            },
        )
        st.caption(
            "Resíduo positivo: subestimação; negativo: superestimação. Linha vermelha: erro zero. Escalas próprias por subsistema."
        )
        csv_download(
            "Baixar resíduos em CSV",
            residual_data.rename(
                columns={
                    "din_instante": "Data e hora",
                    "fold": "Janela",
                    "id_subsistema": "Subsistema",
                    "real_mw": "Carga observada (MW)",
                    "Random Forest": "Carga prevista (MW)",
                    "residuo_mw": "Resíduo (MW)",
                }
            ),
            "residuos_previsao.csv",
        )
    future = data["future"]
    future = future[future["id_subsistema"].astype(str) == subsystem].sort_values("din_instante")
    champion = str(future["modelo_recomendado"].iloc[0])
    best_mae = float(metrics.iloc[0]["mae_mw"])
    f1, f2 = st.columns(2)
    f1.metric("Modelo recomendado", champion)
    f2.metric("MAE fora da amostra", f"{br_number(best_mae, 1)} MW")
    if champion != "Random Forest":
        st.info(f"Modelo selecionado pelo menor MAE no backtesting: {champion}.")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=future["din_instante"],
            y=future["limite_superior_90_mw"],
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future["din_instante"],
            y=future["limite_inferior_90_mw"],
            fill="tonexty",
            fillcolor="rgba(86, 77, 185, .18)",
            line={"width": 0},
            name="Intervalo empírico de 90%",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future["din_instante"],
            y=future["previsao_mw"],
            name=champion,
            line={"color": "#564db9", "width": 3},
        )
    )
    fig.update_layout(
        title=f"Previsão das próximas 24 horas — {champion}",
        yaxis_title="Carga (MW)",
        hovermode="x unified",
    )
    show_chart(themed_figure(fig), width="stretch", theme=chart_theme)
    importance = data["importance"]
    importance = importance[importance["id_subsistema"].astype(str) == subsystem].sort_values(
        "importancia", ascending=True
    )
    show_chart(
        themed_figure(
            px.bar(
                importance,
                x="importancia",
                y="variavel",
                orientation="h",
                title="Importância das variáveis no Random Forest final",
            )
        ),
        width="stretch",
        theme=chart_theme,
    )
    csv_download("Baixar previsão D+1", future, f"previsao_24h_{subsystem}.csv")

if active_section == "Regimes operacionais":
    st.subheader("Identificação de padrões operacionais por subsistema")
    st.caption("Seleção pela maior Silhouette, com pelo menos 5% dos registros em cada grupo.")
    validation = data["cluster_validation"]
    validation = validation[validation["id_subsistema"].astype(str) == subsystem]
    selected_k = int(validation["k_selecionado"].iloc[0])
    v1, v2 = st.columns([2, 1])
    show_chart(
        themed_figure(
            px.line(
                validation,
                x="k",
                y="silhouette",
                markers=True,
                title="Seleção do número de clusters",
            )
        ),
        container=v1,
        width="stretch",
        theme=chart_theme,
    )
    v2.metric("k selecionado", selected_k)
    v2.metric(
        "Silhouette", f"{validation.loc[validation['k'] == selected_k, 'silhouette'].iloc[0]:.3f}"
    )
    v2.metric(
        "Estabilidade ARI",
        f"{validation.loc[validation['k'] == selected_k, 'estabilidade_ari'].iloc[0]:.3f}",
    )
    global_validation = data["cluster_validation"]
    global_validation = global_validation[
        global_validation["id_subsistema"].astype(str) == "GLOBAL"
    ]
    if not global_validation.empty:
        global_k = int(global_validation["k_selecionado"].iloc[0])
        global_selected = global_validation[global_validation["k"] == global_k].iloc[0]
        regional_selected = validation[validation["k"] == selected_k].iloc[0]
        cluster_comparison = pd.DataFrame(
            [
                {
                    "escopo": f"Regional ({subsystem})",
                    "k": selected_k,
                    "silhouette": regional_selected["silhouette"],
                    "davies_bouldin": regional_selected["davies_bouldin"],
                    "estabilidade_ari": regional_selected["estabilidade_ari"],
                },
                {
                    "escopo": "Modelo único nacional",
                    "k": global_k,
                    "silhouette": global_selected["silhouette"],
                    "davies_bouldin": global_selected["davies_bouldin"],
                    "estabilidade_ari": global_selected["estabilidade_ari"],
                },
            ]
        ).rename(
            columns={
                "escopo": "Escopo",
                "k": "Número de grupos",
                "silhouette": "Silhouette",
                "davies_bouldin": "Davies–Bouldin",
                "estabilidade_ari": "Estabilidade (ARI)",
            }
        )
        cluster_style = cluster_comparison.style.format(
            {
                name: lambda value: br_number(value, 4)
                for name in ("Silhouette", "Davies–Bouldin", "Estabilidade (ARI)")
            },
            escape="html",
        )
        if light_mode:
            st.markdown(
                f'<div class="tcc-light-table">{cluster_style.hide(axis="index").to_html()}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.dataframe(cluster_style, width="stretch", hide_index=True)
    group_colors = list(CHART_PALETTES[selected_palette])
    group_palette = {f"Grupo {i}": color for i, color in enumerate(group_colors)}
    group_order = [f"Grupo {i}" for i in range(selected_k)]
    sample = sample_valid_regimes(filtered)
    if "regime_operacional" in sample:
        sample = sample.copy()
        sample["hover_data_hora"] = sample["din_instante"].dt.strftime("%d/%m/%Y %H:%M")
        sample["hover_carga"] = sample["val_cargaenergiahomwmed"].map(
            lambda value: br_number(value, 1)
        )
        sample["hover_cmo"] = sample["val_cmo"].map(lambda value: br_number(value, 2))
        regime_fig = px.scatter(
            sample,
            x="val_cargaenergiahomwmed",
            y="val_cmo",
            color="regime_operacional",
            color_discrete_map=group_palette,
            category_orders={"regime_operacional": group_order},
            custom_data=["regime_operacional", "hover_data_hora", "hover_carga", "hover_cmo"],
            title="Regimes no espaço carga × CMO",
            labels={
                "val_cargaenergiahomwmed": "Carga (MW)",
                "val_cmo": "CMO (R$/MWh)",
                "regime_operacional": "Grupo",
            },
        )
        regime_fig.update_traces(
            hovertemplate=(
                "Grupo: %{customdata[0]}<br>"
                "Data e hora: %{customdata[1]}<br>"
                "Carga: %{customdata[2]} MW<br>"
                "CMO: R$ %{customdata[3]}/MWh<extra></extra>"
            )
        )
        show_chart(themed_figure(regime_fig), width="stretch", theme=chart_theme)
        st.caption("Carga e CMO nas unidades originais. As cores identificam os grupos.")
    centroids = data["centroids"]
    centroids = centroids[centroids["id_subsistema"].astype(str) == subsystem]

    st.subheader("Visualização dos grupos por componentes principais (PCA)")
    feature_text = str(validation.loc[validation["k"] == selected_k, "variaveis"].iloc[0])
    projection_features = [name.strip() for name in feature_text.split(",") if name.strip()]
    try:
        projection = cluster_projection(region, centroids, projection_features)
    except ValueError as error:
        st.info(f"Projeção indisponível: {error}")
    else:
        projected_period = projection.points[
            projection.points["din_instante"].dt.date.between(start_date, end_date)
        ]
        projected_sample = sample_valid_regimes(projected_period)
        pc1, pc2 = projection.explained_variance_ratio
        pc1_label = f"CP1 ({br_number(100 * pc1, 2)}%)"
        pc2_label = f"CP2 ({br_number(100 * pc2, 2)}%)"
        if projected_sample.empty:
            st.info("O período selecionado está sem registros válidos para a projeção.")
        else:
            pca_fig = px.scatter(
                projected_sample,
                x="cp1",
                y="cp2",
                color="grupo",
                color_discrete_map=group_palette,
                category_orders={"grupo": group_order},
                labels={"cp1": pc1_label, "cp2": pc2_label, "grupo": "Grupo"},
                custom_data=["grupo", "din_instante"],
                title=f"Projeção PCA dos agrupamentos ({subsystem})",
            )
            pca_fig.update_traces(
                marker={"size": 5, "opacity": 0.45},
                hovertemplate="%{customdata[0]}<br>Data e hora: %{customdata[1]|%d/%m/%Y %H:%M}<br>CP1: %{x:.3f}<br>CP2: %{y:.3f}<extra></extra>",
            )
            for center in projection.centroids.itertuples():
                pca_fig.add_trace(
                    go.Scatter(
                        x=[center.cp1],
                        y=[center.cp2],
                        mode="markers+text",
                        text=[center.grupo],
                        textposition="top center",
                        showlegend=False,
                        name=center.grupo,
                        legendgroup=center.grupo,
                        marker={
                            "symbol": "diamond",
                            "size": 16,
                            "color": group_palette[center.grupo],
                            "line": {"color": "#111111", "width": 2},
                        },
                        hovertemplate=f"Centroide projetado: {center.grupo}<extra></extra>",
                    )
                )
            pca_fig.update_yaxes(scaleanchor="x", scaleratio=1)
            show_chart(themed_figure(pca_fig), width="stretch", theme=chart_theme)
        st.caption(
            f"Variância representada: {br_number(100 * (pc1 + pc2), 2)}%. PCA e centroides do histórico completo; "
            "pontos do período selecionado, até 3.000. Grupos originais mantidos."
        )
        with st.expander("Variáveis e coeficientes dos componentes"):
            component_labels = {
                "fator_carga_observado": "Carga relativa",
                "val_cmo": "CMO",
                "rampa_carga_pct_h": "Rampa de carga",
                "participacao_termica_pct": "Participação térmica",
            }
            coefficients = projection.components.rename(
                index=component_labels, columns={"cp1": "CP1", "cp2": "CP2"}
            )
            coefficients.index.name = "Variável"
            st.dataframe(coefficients.style.format("{:.4f}"), width="stretch")
            st.caption(
                "Cada componente é uma combinação linear das variáveis com extremos limitados e escala robusta. O PCA centraliza essas entradas pela média. Os coeficientes indicam o peso e o sentido de cada variável nessa combinação."
            )
        csv_download("Baixar projeção PCA", projected_period, f"projecao_pca_{subsystem}.csv")

    st.subheader("Centroides em unidades físicas")
    centroid_display = centroids.drop(
        columns=["regime_operacional_original"], errors="ignore"
    ).rename(
        columns={
            "fator_carga_observado": "Carga relativa",
            "val_cmo": "CMO (R$/MWh)",
            "rampa_carga_pct_h": "Rampa de carga (%/h)",
            "participacao_termica_pct": "Participação térmica (%)",
            "cluster_id": "Identificador do grupo",
            "indice_regime": "Índice de nomeação original",
            "regime_operacional": "Grupo",
            "id_subsistema": "Subsistema",
        }
    )
    centroid_style = centroid_display.style.format(
        {
            name: lambda value: br_number(value, 4)
            for name in (
                "Carga relativa",
                "CMO (R$/MWh)",
                "Rampa de carga (%/h)",
                "Participação térmica (%)",
                "Índice de nomeação original",
            )
            if name in centroid_display
        },
        escape="html",
    )
    if light_mode:
        st.markdown(
            f'<div class="tcc-light-table">{centroid_style.hide(axis="index").to_html()}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.dataframe(centroid_style, width="stretch", hide_index=True)
    st.caption("Centroides caracterizam os grupos. Índice original mantido para auditoria.")

    if not centroids.empty:
        st.subheader("Perfil dos grupos em gráfico estrela")
        try:
            radar_profile = centroid_radar_profile(region, centroids, projection_features)
        except ValueError as error:
            st.info(f"Gráfico estrela indisponível: {error}")
        else:
            radar_labels = {
                "fator_carga_observado": "Carga relativa",
                "val_cmo": "CMO",
                "rampa_carga_pct_h": "Rampa de carga",
                "participacao_termica_pct": "Participação térmica",
            }
            radar_units = {
                "fator_carga_observado": "",
                "val_cmo": " R$/MWh",
                "rampa_carga_pct_h": " %/h",
                "participacao_termica_pct": " %",
            }
            radar_fig = go.Figure()
            for cluster_id, profile in radar_profile.groupby("cluster_id", sort=True):
                closed = pd.concat([profile, profile.iloc[:1]], ignore_index=True)
                group_name = f"Grupo {cluster_id}"
                radar_fig.add_trace(
                    go.Scatterpolar(
                        r=closed["escala_0_100"],
                        theta=closed["variavel"].map(radar_labels),
                        mode="lines+markers",
                        fill="toself",
                        name=group_name,
                        legendgroup=group_name,
                        line={"width": 3},
                        customdata=np.column_stack(
                            [
                                closed["valor_original"].map(lambda value: br_number(value, 3))
                                + closed["variavel"].map(radar_units),
                                closed["escala_0_100"].map(lambda value: br_number(value, 1)),
                            ]
                        ),
                        hovertemplate=(
                            f"<b>{group_name}</b><br>%{{theta}}<br>"
                            "Valor original: %{customdata[0]}<br>"
                            "Escala normalizada: %{customdata[1]}<extra></extra>"
                        ),
                    )
                )
            radar_fig.update_layout(
                title=f"Perfil dos centroides ({subsystem})",
                polar={"radialaxis": {"range": [0, 100], "tickvals": [0, 25, 50, 75, 100]}},
                height=570,
                margin={"t": 90, "b": 55, "l": 110, "r": 110},
                legend={"orientation": "h", "y": -0.12, "x": 0.5, "xanchor": "center"},
            )
            show_chart(
                themed_figure(radar_fig),
                width="stretch",
                theme=chart_theme,
                config={"toImageButtonOptions": {"filename": "perfil_grupos_estrela"}},
            )
            st.caption(
                "Escala visual de 0 a 100: 0 corresponde ao percentil 1 e 100 ao percentil 99 "
                "do histórico válido completo de cada variável no subsistema. Valores constantes "
                "recebem 50. As posições expressam magnitudes relativas. "
                "A tabela e a caixa do gráfico apresentam os valores originais."
            )
            csv_download(
                "Baixar dados do gráfico estrela",
                radar_profile,
                f"perfil_grupos_estrela_{subsystem}.csv",
            )
        centroid_variables = [
            ("fator_carga_observado", "Carga relativa", "Carga relativa", 3),
            ("val_cmo", "Custo Marginal de Operação", "CMO (R$/MWh)", 1),
            ("rampa_carga_pct_h", "Rampa de carga", "Rampa (%/h)", 2),
            ("participacao_termica_pct", "Participação térmica", "Participação (%)", 2),
        ]
        ordered_centroids = centroids.sort_values("cluster_id")
        centroid_figure = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[item[1] for item in centroid_variables],
            vertical_spacing=0.22,
            horizontal_spacing=0.17,
        )
        for index, (variable, _, unit, decimals) in enumerate(centroid_variables):
            row, col = index // 2 + 1, index % 2 + 1
            for group_index, (_, centroid) in enumerate(ordered_centroids.iterrows()):
                group_name = f"Grupo {int(centroid['cluster_id'])}"
                value = float(centroid[variable])
                centroid_figure.add_trace(
                    go.Bar(
                        x=[group_name],
                        y=[value],
                        name=group_name,
                        legendgroup=group_name,
                        showlegend=index == 0,
                        marker_color=group_colors[group_index % len(group_colors)],
                        text=[br_number(value, decimals)],
                        textposition="outside",
                        cliponaxis=False,
                        textfont={"size": 20},
                        hovertemplate=f"{group_name}<br>{unit}: %{{y:.{decimals}f}}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
            values = ordered_centroids[variable].dropna()
            low, high = min(0.0, float(values.min())), max(0.0, float(values.max()))
            padding = max(high - low, 0.01) * 0.22
            centroid_figure.update_yaxes(
                title_text=unit,
                range=[low - padding if low < 0 else 0, high + padding],
                row=row,
                col=col,
            )
            centroid_figure.update_xaxes(title_text="Grupo", row=row, col=col)
            centroid_figure.add_hline(y=0, line_color="#888888", line_width=1, row=row, col=col)
        centroid_figure.update_layout(
            title=f"Características médias dos grupos ({subsystem})",
            height=850,
            margin={"t": 140, "b": 80, "l": 100, "r": 50},
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": 1.12,
                "yanchor": "bottom",
            },
            bargap=0.35,
        )
        centroid_figure.update_annotations(font_size=20)
        show_chart(
            themed_figure(centroid_figure),
            width="stretch",
            theme=chart_theme,
            config={
                "toImageButtonOptions": {
                    "filename": "centroides_clusters",
                    "width": 1400,
                    "height": 1100,
                }
            },
        )
        st.caption(
            "Valores centrais dos grupos nas unidades originais, obtidos a partir da base "
            "usada no agrupamento. Cada painel possui sua própria escala. Os números dos grupos "
            "são identificadores e não representam níveis de risco. "
            "O período selecionado na barra lateral não recalcula os centroides."
        )
        csv_download("Baixar centroides em CSV", centroid_display, "centroides_clusters.csv")

if active_section == "Qualidade e origem":
    quality = data["quality"]
    reports = [quality.get("macro", {}), quality.get("micro", {})]
    quality_summary_rows = []
    for report in reports:
        show_time = report.get("expected_frequency_minutes", 0) < 1440
        issue_counts = {
            item.get("classification"): int(item.get("count", 0))
            for item in report.get("issue_summary", [])
        }
        quality_summary_rows.append(
            {
                "Base": quality_dataset_label(report.get("dataset", "Base")),
                "Nota": f"{report.get('quality_score', 0):.1f}/100",
                "Registros": f"{report.get('rows', 0):,}".replace(",", "."),
                "Período": (
                    f"{format_quality_datetime(report.get('start'), include_time=show_time)}"
                    f"<br>a {format_quality_datetime(report.get('end'), include_time=show_time)}"
                ),
                "Ausências relevantes": f"{issue_counts.get('Ausência relevante', 0):,}".replace(
                    ",", "."
                ),
                "Não aplicáveis": f"{issue_counts.get('Não aplicável', 0):,}".replace(",", "."),
            }
        )
    quality_summary = pd.DataFrame(quality_summary_rows)
    quality_header_color = "#2F5597" if light_mode else "#31333F"
    quality_cell_color = "#FFFFFF" if light_mode else "#0E1117"
    quality_font_color = "#111111" if light_mode else "#FAFAFA"
    quality_figure = go.Figure(
        data=[
            go.Table(
                columnwidth=[125, 95, 105, 245, 155, 135],
                header={
                    "values": [f"<b>{column}</b>" for column in quality_summary.columns],
                    "fill_color": quality_header_color,
                    "line": {"color": "#A6B0BF" if light_mode else "#555866", "width": 1},
                    "font": {"color": "#FFFFFF", "size": 18},
                    "align": "center",
                    "height": 42,
                },
                cells={
                    "values": [quality_summary[column] for column in quality_summary.columns],
                    "fill_color": quality_cell_color,
                    "line": {"color": "#A6B0BF" if light_mode else "#555866", "width": 1},
                    "font": {"color": quality_font_color, "size": 17},
                    "align": "center",
                    "height": 72,
                },
            )
        ]
    )
    # O Plotly pode ampliar linhas com <br>; reserve folga para a última linha.
    quality_figure_height = 80 + 42 + 80 * len(quality_summary) + 30
    quality_figure.update_layout(
        title="Resumo da qualidade dos dados",
        title_font={"color": quality_font_color, "size": 26},
        paper_bgcolor=quality_cell_color,
        margin={"t": 80, "r": 25, "b": 30, "l": 25},
        height=quality_figure_height,
    )
    show_chart(
        quality_figure,
        width="stretch",
        theme=chart_theme,
        config={
            "displaylogo": False,
            "toImageButtonOptions": {
                "format": "png",
                "filename": "qualidade_dados",
                "width": 1400,
                "height": quality_figure_height,
                "scale": 2,
            },
        },
    )
    st.caption(
        "Os dados ausentes foram mantidos sem substituição por zero. "
        "Campos que não se aplicam a determinados subsistemas não reduziram a nota de qualidade."
    )
    for report in reports:
        for warning in report.get("warnings", []):
            if (
                "valores ausentes relevantes" in warning
                or "ausências classificadas como não aplicáveis" in warning
            ):
                continue
            message = f"{quality_dataset_label(report.get('dataset', 'Base'))}: {humanize_quality_text(warning)}"
            if "não aplicáveis" in warning or "ocorrências operacionais" in warning:
                st.info(message)
            else:
                st.warning(message)
    micro_report = quality.get("micro", {})
    physical_negative = micro_report.get("negative_by_column", {})
    operational_negative = micro_report.get("informational_negative_by_column", {})
    n_physical = sum(physical_negative.values())
    n_operational = sum(operational_negative.values())
    neg_col1, neg_col2 = st.columns(2)
    neg_col1.metric("Possíveis inconsistências físicas", f"{n_physical:,}".replace(",", "."))
    neg_col1.caption("Valores negativos em carga ou geração.")
    neg_col2.metric("CMO negativo preservado", f"{n_operational:,}".replace(",", "."))
    neg_col2.caption(
        "Ocorrência operacional mantida nos cálculos, sem substituição e sem penalidade na nota."
    )
    issue_summary = pd.DataFrame(micro_report.get("issue_summary", []))
    if not issue_summary.empty:
        issue_summary = issue_summary[issue_summary["count"] > 0].copy()
        issue_summary = issue_summary.rename(
            columns={
                "classification": "Classificação",
                "count": "Ocorrências",
                "affects_score": "Afeta a nota",
                "calculation_policy": "Regra de uso",
            }
        )
        issue_summary["Afeta a nota"] = issue_summary["Afeta a nota"].map(
            {True: "Sim", False: "Não"}
        )
        st.subheader("Classificação das ocorrências")
        if light_mode:
            issue_html = issue_summary.to_html(
                index=False,
                border=0,
                formatters={"Ocorrências": lambda value: f"{int(value):,}".replace(",", ".")},
                escape=True,
            )
            st.markdown(
                f'<div class="tcc-light-table">{issue_html}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.dataframe(issue_summary, width="stretch", hide_index=True)
    st.subheader("Completude da matriz horária")
    missing_pct = micro_report.get(
        "actionable_missing_percent_by_column",
        micro_report.get("missing_percent_by_column", {}),
    )
    missing = pd.DataFrame(
        {
            "Grandeza": [quality_column_label(column) for column in missing_pct],
            "Ausência (%)": list(missing_pct.values()),
        }
    )
    if not missing.empty:
        show_chart(
            themed_figure(
                px.bar(
                    missing.sort_values("Ausência (%)"),
                    x="Ausência (%)",
                    y="Grandeza",
                    orientation="h",
                    title="Percentual de ausências relevantes",
                )
            ),
            width="stretch",
            theme=chart_theme,
        )
    st.caption(
        "Fonte: [ONS](https://dados.ons.org.br/). Licença CC BY, conforme o aviso legal dos conjuntos. "
        "Tratamentos: padronização, remoção de duplicidades, agregação e integração. "
        "Arquivos brutos preservados separadamente."
    )
    with st.expander("Manifesto das fontes e hashes SHA-256"):
        st.json(data["manifest"], expanded=False)
