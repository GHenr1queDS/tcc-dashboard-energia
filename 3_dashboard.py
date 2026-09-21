from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from tcc_energia.dashboard_utils import sample_valid_regimes, summarize_interchange_behavior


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
    for name in ("quality", "manifest", "model_metadata"):
        path = ARTIFACTS / {
            "quality": "qualidade_dados.json",
            "manifest": "manifesto_fontes.json",
            "model_metadata": "metadados_modelos.json",
        }[name]
        loaded[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return loaded


def br_number(value: float, decimals: int = 1) -> str:
    if pd.isna(value):
        return "N/D"
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def csv_download(label: str, frame: pd.DataFrame, filename: str) -> None:
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv")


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
subsystem = st.sidebar.selectbox("Subsistema", subsystems, index=subsystems.index("SE") if "SE" in subsystems else 0)
region = micro[micro["id_subsistema"].astype(str) == subsystem].copy()
region_macro = macro[macro["id_subsistema"].astype(str) == subsystem].copy()
min_date, max_date = region["din_instante"].dt.date.min(), region["din_instante"].dt.date.max()
period = st.sidebar.date_input("Período de análise", value=(max(min_date, max_date - timedelta(days=30)), max_date), min_value=min_date, max_value=max_date)
if isinstance(period, tuple) and len(period) == 2:
    start_date, end_date = period
else:
    start_date = end_date = period
filtered = region[region["din_instante"].dt.date.between(start_date, end_date)].copy()

load_alert = st.sidebar.slider("Alerta de fator de carga", 0.70, 1.00, 0.90, 0.01)
ramp_alert = st.sidebar.slider("Alerta de rampa |%/h|", 1.0, 20.0, 5.0, 0.5)
cmo_alert = st.sidebar.number_input("Alerta de CMO (R$/MWh)", min_value=0.0, value=150.0, step=10.0)

st.title("Painel de Inteligência Operacional do SIN")
st.caption("Dados abertos do ONS • modelos avaliados fora da amostra • ausência de dado preservada como ausência")

latest = region["din_instante"].max()
alerts = filtered[
    (filtered.get("fator_carga_observado", pd.Series(index=filtered.index, dtype=float)) >= load_alert)
    | (filtered.get("rampa_carga_pct_h", pd.Series(index=filtered.index, dtype=float)).abs() >= ramp_alert)
    | (filtered["val_cmo"] >= cmo_alert)
    | filtered.get("anomalia_operacional", pd.Series(False, index=filtered.index)).fillna(False)
]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Último dado horário", latest.strftime("%d/%m/%Y %H:%M"))
c2.metric("Pico no período", f"{br_number(filtered['val_cargaenergiahomwmed'].max(), 0)} MW")
c3.metric("CMO máximo", f"R$ {br_number(filtered['val_cmo'].max(), 2)}/MWh")
c4.metric("Ocorrências de alerta", f"{len(alerts):,}".replace(",", "."))

overview_tab, operation_tab, forecast_tab, cluster_tab, quality_tab = st.tabs(
    ["Visão sistêmica", "Operação elétrica", "Previsão D+1", "Regimes operacionais", "Qualidade e origem"]
)

with overview_tab:
    st.subheader("Comparação entre subsistemas")
    comparison_source = micro[micro["din_instante"].dt.date.between(start_date, end_date)].copy()
    comparison = comparison_source.groupby("id_subsistema").agg(
        carga_media_mw=("val_cargaenergiahomwmed", "mean"),
        pico_carga_mw=("val_cargaenergiahomwmed", "max"),
        cmo_medio_rs_mwh=("val_cmo", "mean"),
        cmo_maximo_rs_mwh=("val_cmo", "max"),
    ).reset_index()
    exchange_behavior = summarize_interchange_behavior(comparison_source)
    if not exchange_behavior.empty:
        comparison = comparison.merge(exchange_behavior, on="id_subsistema", how="left")
    else:
        comparison["saldo_intercambio_medio_mw"] = np.nan
    left, right = st.columns(2)
    left.plotly_chart(px.bar(comparison, x="id_subsistema", y="pico_carga_mw", title="Pico de carga por subsistema", labels={"pico_carga_mw": "MW", "id_subsistema": "Subsistema"}), width="stretch")
    right.plotly_chart(px.bar(comparison, x="id_subsistema", y="cmo_medio_rs_mwh", title="CMO médio por subsistema", labels={"cmo_medio_rs_mwh": "R$/MWh", "id_subsistema": "Subsistema"}), width="stretch")
    if comparison["saldo_intercambio_medio_mw"].notna().any():
        st.plotly_chart(
            px.bar(
                comparison,
                x="id_subsistema",
                y="saldo_intercambio_medio_mw",
                color="saldo_intercambio_medio_mw",
                color_continuous_scale="RdBu",
                color_continuous_midpoint=0,
                title="Saldo médio de intercâmbio por subsistema",
                labels={"saldo_intercambio_medio_mw": "Saldo (MW)", "id_subsistema": "Subsistema"},
            ),
            width="stretch",
        )
        st.caption("Saldo positivo indica importação líquida; saldo negativo indica exportação líquida. A média isolada não determina que o subsistema opere sempre no mesmo sentido.")
        st.subheader("Predominância do intercâmbio no período")
        behavior_table = comparison[[
            "id_subsistema",
            "saldo_intercambio_medio_mw",
            "saldo_intercambio_mediano_mw",
            "horas_importadoras_pct",
            "horas_exportadoras_pct",
            "comportamento",
        ]].rename(columns={
            "id_subsistema": "Subsistema",
            "saldo_intercambio_medio_mw": "Saldo médio (MW)",
            "saldo_intercambio_mediano_mw": "Saldo mediano (MW)",
            "horas_importadoras_pct": "Horas importadoras (%)",
            "horas_exportadoras_pct": "Horas exportadoras (%)",
            "comportamento": "Comportamento",
        })
        st.dataframe(
            behavior_table.style.format({
                "Saldo médio (MW)": "{:.1f}",
                "Saldo mediano (MW)": "{:.1f}",
                "Horas importadoras (%)": "{:.1f}%",
                "Horas exportadoras (%)": "{:.1f}%",
            }),
            width="stretch",
            hide_index=True,
        )
        st.caption("A classificação é feita apenas quando importação ou exportação ocorre em pelo menos 60% das horas selecionadas. Abaixo desse limite, o comportamento é apresentado como bidirecional/alternante.")
    st.subheader(f"Evolução diária — {subsystem}")
    daily = filtered.set_index("din_instante").resample("1D").agg(carga_media_mw=("val_cargaenergiahomwmed", "mean"), cmo_medio=("val_cmo", "mean")).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["din_instante"], y=daily["carga_media_mw"], name="Carga média (MW)", yaxis="y"))
    fig.add_trace(go.Scatter(x=daily["din_instante"], y=daily["cmo_medio"], name="CMO médio (R$/MWh)", yaxis="y2"))
    fig.update_layout(yaxis={"title": "Carga (MW)"}, yaxis2={"title": "CMO (R$/MWh)", "overlaying": "y", "side": "right"}, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    csv_download("Baixar comparação em CSV", comparison, "comparacao_subsistemas.csv")

with operation_tab:
    selected_day = st.date_input("Dia operacional", value=max_date, min_value=min_date, max_value=max_date, key="operation_day")
    day = region[region["din_instante"].dt.date == selected_day].copy()
    if day.empty:
        st.warning("Não há dados para a data selecionada.")
    else:
        energy_mwh = day["val_cargaenergiahomwmed"].sum()
        peak_row = day.loc[day["val_cargaenergiahomwmed"].idxmax()]
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Energia requerida no dia", f"{br_number(energy_mwh, 0)} MWh")
        o2.metric("Ponta de carga", f"{br_number(peak_row['val_cargaenergiahomwmed'], 0)} MW", peak_row["din_instante"].strftime("%H:%M"))
        daily_load_factor = day["val_cargaenergiahomwmed"].mean() / day["val_cargaenergiahomwmed"].max()
        o3.metric("Fator de carga diário", f"{br_number(daily_load_factor * 100, 1)}%")
        o4.metric("Maior rampa", f"{br_number(day.get('rampa_carga_mw_h', pd.Series([np.nan])).abs().max(), 0)} MW/h")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=day["din_instante"], y=day["val_cargaenergiahomwmed"], fill="tozeroy", name="Carga"))
        fig.update_layout(title="Curva de carga horária", xaxis_title="Hora", yaxis_title="MW", hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        st.plotly_chart(px.line(day, x="din_instante", y="val_cmo", title="CMO semi-horário associado à hora", labels={"din_instante": "Hora", "val_cmo": "R$/MWh"}, line_shape="hv"), width="stretch")
        available_generation = [column for column in GENERATION if column in day and day[column].notna().any()]
        if available_generation and day[available_generation].sum(axis=1, min_count=1).notna().any():
            st.plotly_chart(px.area(day, x="din_instante", y=available_generation, title="Composição da geração", labels={"value": "Geração (MW)", "variable": "Fonte", "din_instante": "Hora"}), width="stretch")
            if "balanco_geracao_intercambio_carga_mw" in day and day["balanco_geracao_intercambio_carga_mw"].notna().any():
                st.plotly_chart(
                    px.line(
                        day,
                        x="din_instante",
                        y="balanco_geracao_intercambio_carga_mw",
                        title="Balanço geração + intercâmbio − carga",
                        labels={"balanco_geracao_intercambio_carga_mw": "Balanço aproximado (MW)", "din_instante": "Hora"},
                    ),
                    width="stretch",
                )
                st.caption("Indicador aproximado: incorpora o saldo de intercâmbio verificado, mas ainda não representa margem de reserva nem contabiliza explicitamente todas as perdas e componentes do balanço.")
            elif "balanco_geracao_carga_proxy_mw" in day:
                st.caption("A diferença entre geração e carga é parcial porque o intercâmbio não está disponível nesta matriz. O resultado não representa margem de reserva.")
        else:
            st.info("Geração por fonte indisponível para o dia. O painel não converte ausência em geração zero.")
        if "saldo_intercambio_mw" in day and day["saldo_intercambio_mw"].notna().any():
            st.subheader("Intercâmbio do subsistema")
            exchange_cols = st.columns(3)
            exchange_cols[0].metric("Importação média", f"{br_number(day['importacao_mw'].mean(), 0)} MW")
            exchange_cols[1].metric("Exportação média", f"{br_number(day['exportacao_mw'].mean(), 0)} MW")
            exchange_cols[2].metric("Saldo médio", f"{br_number(day['saldo_intercambio_mw'].mean(), 0)} MW")
            exchange_chart = day.melt(
                id_vars=["din_instante"],
                value_vars=["importacao_mw", "exportacao_mw", "saldo_intercambio_mw"],
                var_name="Grandeza",
                value_name="MW",
            )
            st.plotly_chart(px.line(exchange_chart, x="din_instante", y="MW", color="Grandeza", title="Importação, exportação e saldo verificados"), width="stretch")
        else:
            st.info("Intercâmbio indisponível nesta matriz. Refaça a coleta para incorporar o novo conjunto do ONS.")
        day_alerts = day[(day.get("fator_carga_observado", 0) >= load_alert) | (day.get("rampa_carga_pct_h", 0).abs() >= ramp_alert) | (day["val_cmo"] >= cmo_alert) | day.get("anomalia_operacional", pd.Series(False, index=day.index)).fillna(False)]
        st.subheader("Eventos definidos pelo usuário")
        st.dataframe(day_alerts[[c for c in ("din_instante", "val_cargaenergiahomwmed", "fator_carga_observado", "rampa_carga_mw_h", "rampa_carga_pct_h", "val_cmo", "escore_anomalia_rampa", "escore_anomalia_cmo", "regime_operacional") if c in day_alerts]], width="stretch", hide_index=True)
        csv_download("Baixar dia operacional", day, f"operacao_{subsystem}_{selected_day}.csv")

with forecast_tab:
    metrics = data["metrics"]
    metrics = metrics[metrics["id_subsistema"].astype(str) == subsystem].sort_values("mae_mw")
    st.subheader("Backtesting temporal com janelas expansivas")
    st.caption("Todas as previsões são D+1: cada hora usa apenas informações disponíveis pelo menos 24 horas antes. R² é coeficiente de determinação, não porcentagem de acerto.")
    st.dataframe(metrics.style.format({"mae_mw": "{:.1f}", "rmse_mw": "{:.1f}", "mape_pct": "{:.2f}%", "smape_pct": "{:.2f}%", "r2": "{:.3f}"}), width="stretch", hide_index=True)
    backtest = data["backtest"]
    backtest = backtest[backtest["id_subsistema"].astype(str) == subsystem].sort_values("din_instante").tail(14 * 24)
    chart_data = backtest.melt(id_vars=["din_instante"], value_vars=[c for c in ("real_mw", "Random Forest", "Persistência 24h", "Sazonal 168h", "Média 24h/168h") if c in backtest], var_name="série", value_name="MW")
    st.plotly_chart(px.line(chart_data, x="din_instante", y="MW", color="série", title="Últimas duas semanas do backtesting"), width="stretch")
    future = data["future"]
    future = future[future["id_subsistema"].astype(str) == subsystem].sort_values("din_instante")
    champion = str(future["modelo_recomendado"].iloc[0])
    best_mae = float(metrics.iloc[0]["mae_mw"])
    f1, f2 = st.columns(2)
    f1.metric("Modelo recomendado", champion)
    f2.metric("MAE fora da amostra", f"{br_number(best_mae, 1)} MW")
    if champion != "Random Forest":
        st.info("O Random Forest não superou a referência sazonal neste subsistema. O painel usa automaticamente o modelo com menor MAE.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=future["din_instante"], y=future["limite_superior_90_mw"], line={"width": 0}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=future["din_instante"], y=future["limite_inferior_90_mw"], fill="tonexty", fillcolor="rgba(86, 77, 185, .18)", line={"width": 0}, name="Intervalo empírico de 90%"))
    fig.add_trace(go.Scatter(x=future["din_instante"], y=future["previsao_mw"], name=champion, line={"color": "#564db9", "width": 3}))
    fig.update_layout(title=f"Previsão das próximas 24 horas — {champion}", yaxis_title="Carga (MW)", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    importance = data["importance"]
    importance = importance[importance["id_subsistema"].astype(str) == subsystem].sort_values("importancia", ascending=True)
    st.plotly_chart(px.bar(importance, x="importancia", y="variavel", orientation="h", title="Importância das variáveis no modelo final"), width="stretch")
    csv_download("Baixar previsão D+1", future, f"previsao_24h_{subsystem}.csv")

with cluster_tab:
    st.subheader("Identificação de padrões operacionais por subsistema")
    st.caption("O número de clusters é escolhido pelo maior Silhouette entre soluções com grupo mínimo de 5%. Davies–Bouldin, Calinski–Harabasz e estabilidade ARI permanecem visíveis para auditoria.")
    validation = data["cluster_validation"]
    validation = validation[validation["id_subsistema"].astype(str) == subsystem]
    selected_k = int(validation["k_selecionado"].iloc[0])
    v1, v2 = st.columns([2, 1])
    v1.plotly_chart(px.line(validation, x="k", y="silhouette", markers=True, title="Seleção do número de clusters"), width="stretch")
    v2.metric("k selecionado", selected_k)
    v2.metric("Silhouette", f"{validation.loc[validation['k'] == selected_k, 'silhouette'].iloc[0]:.3f}")
    v2.metric("Estabilidade ARI", f"{validation.loc[validation['k'] == selected_k, 'estabilidade_ari'].iloc[0]:.3f}")
    global_validation = data["cluster_validation"]
    global_validation = global_validation[global_validation["id_subsistema"].astype(str) == "GLOBAL"]
    if not global_validation.empty:
        global_k = int(global_validation["k_selecionado"].iloc[0])
        global_selected = global_validation[global_validation["k"] == global_k].iloc[0]
        regional_selected = validation[validation["k"] == selected_k].iloc[0]
        st.dataframe(pd.DataFrame([
            {"escopo": f"Regional — {subsystem}", "k": selected_k, "silhouette": regional_selected["silhouette"], "davies_bouldin": regional_selected["davies_bouldin"], "estabilidade_ari": regional_selected["estabilidade_ari"]},
            {"escopo": "Modelo único nacional", "k": global_k, "silhouette": global_selected["silhouette"], "davies_bouldin": global_selected["davies_bouldin"], "estabilidade_ari": global_selected["estabilidade_ari"]},
        ]), width="stretch", hide_index=True)
    sample = sample_valid_regimes(filtered)
    if "regime_operacional" in sample:
        st.plotly_chart(px.scatter(sample, x="val_cargaenergiahomwmed", y="val_cmo", color="regime_operacional", hover_data=["din_instante"], title="Regimes no espaço carga × CMO", labels={"val_cargaenergiahomwmed": "Carga (MW)", "val_cmo": "CMO (R$/MWh)"}), width="stretch")
    centroids = data["centroids"]
    centroids = centroids[centroids["id_subsistema"].astype(str) == subsystem]
    st.subheader("Centroides em unidades físicas")
    st.dataframe(centroids, width="stretch", hide_index=True)

with quality_tab:
    quality = data["quality"]
    reports = [quality.get("macro", {}), quality.get("micro", {})]
    qcols = st.columns(max(1, len(reports)))
    for column, report in zip(qcols, reports):
        column.metric(report.get("dataset", "Base"), f"{report.get('quality_score', 0):.1f}/100")
        column.caption(f"{report.get('rows', 0):,} registros • {report.get('start', 'N/D')} a {report.get('end', 'N/D')}".replace(",", "."))
    for report in reports:
        for warning in report.get("warnings", []):
            message = f"{report.get('dataset', 'Base')}: {warning}"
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
    neg_col1.caption("Valores negativos em carga ou geração; exigem verificação na fonte.")
    neg_col2.metric("CMO negativo preservado", f"{n_operational:,}".replace(",", "."))
    neg_col2.caption("Ocorrência operacional mantida nos cálculos, sem substituição e sem penalidade na nota.")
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
        issue_summary["Afeta a nota"] = issue_summary["Afeta a nota"].map({True: "Sim", False: "Não"})
        st.subheader("Classificação das ocorrências")
        st.dataframe(issue_summary, width="stretch", hide_index=True)
    st.subheader("Completude da matriz horária")
    missing_pct = micro_report.get(
        "actionable_missing_percent_by_column",
        micro_report.get("missing_percent_by_column", {}),
    )
    missing = pd.DataFrame({"coluna": list(missing_pct.keys()), "ausencia_pct": list(missing_pct.values())})
    if not missing.empty:
        st.plotly_chart(px.bar(missing.sort_values("ausencia_pct"), x="ausencia_pct", y="coluna", orientation="h", title="Percentual de ausências relevantes"), width="stretch")
    with st.expander("Manifesto das fontes e hashes SHA-256"):
        st.json(data["manifest"], expanded=False)
