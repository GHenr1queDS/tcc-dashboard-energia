"""Paletas dos gráficos, independentes do tema e das cores de aviso."""

from __future__ import annotations

import plotly.graph_objects as go

CHART_PALETTES = {
    "Padrão": ("#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"),
    "Azul e laranja": ("#3282B8", "#E69F45", "#65A86E", "#9467BD", "#CC6677", "#777777"),
    "Alto contraste": ("#8E44AD", "#2E8B57", "#DC143C", "#009DB8", "#B8860B", "#7F8C8D"),
    "Terrosas": ("#5F6F52", "#A44A3F", "#B89432", "#6C584C", "#487A7B", "#8E6E95"),
    # Bright, na ordem publicada por Paul Tol: https://sronpersonalpages.nl/~pault/
    "Daltonismo (Paul Tol)": (
        "#4477AA",
        "#EE6677",
        "#228833",
        "#CCBB44",
        "#66CCEE",
        "#AA3377",
        "#BBBBBB",
    ),
}

SERIES_ORDER = {
    "Random Forest": 0,
    "Carga observada": 1,
    "real_mw": 1,
    "Persistência 24h": 2,
    "Sazonal 168h": 3,
    "Média 24h/168h": 4,
    "Regressão linear": 5,
    "Eólica": 0,
    "Hidroelétrica": 1,
    "Nuclear": 2,
    "Solar": 3,
    "Térmica": 4,
    "Semestre completo": 0,
    "Período parcial": 1,
    "Importação": 0,
    "Exportação": 1,
    "Saldo de intercâmbio": 2,
    "Saldo verificado": 0,
    "Saldo programado": 1,
}


def chart_series_color(name: str, palette_name: str, fallback: int = 0) -> str:
    colors = CHART_PALETTES[palette_name]
    if name.startswith("Grupo ") and name.removeprefix("Grupo ").isdigit():
        index = int(name.removeprefix("Grupo "))
    else:
        index = SERIES_ORDER.get(name, fallback)
    return colors[index % len(colors)]


def with_opacity(color: str, opacity: float) -> str:
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{opacity})"


def apply_chart_palette(figure: go.Figure, palette_name: str, *, light_mode: bool) -> go.Figure:
    if any(trace.type == "table" for trace in figure.data):
        return figure
    colors = CHART_PALETTES[palette_name]
    figure.update_layout(colorway=list(colors))
    anonymous_names: dict[str, int] = {}
    for trace in figure.data:
        if trace.type not in ("scatter", "scattergl", "scatterpolar", "bar"):
            continue
        if getattr(trace.marker, "coloraxis", None):
            neutral = "#E5E7EB" if light_mode else "#64748B"
            axis = trace.marker.coloraxis
            figure.update_layout(
                {axis: {"colorscale": [[0, colors[1]], [0.5, neutral], [1, colors[0]]]}}
            )
            continue
        name = str(trace.legendgroup or trace.name or "")
        if name not in anonymous_names:
            anonymous_names[name] = len(anonymous_names)
        color = chart_series_color(name, palette_name, anonymous_names[name])
        if name == "Intervalo empírico de 90%":
            forecast = next((t for t in reversed(figure.data) if t.name in SERIES_ORDER), None)
            color = (
                chart_series_color(str(forecast.name), palette_name)
                if forecast is not None
                else colors[0]
            )
        if trace.type in ("scatter", "scattergl", "scatterpolar"):
            trace.line.color = color
            if trace.fill and trace.fill != "none":
                trace.fillcolor = with_opacity(
                    color, 0.18 if name == "Intervalo empírico de 90%" else 0.35
                )
        trace.marker.color = color
    return figure
