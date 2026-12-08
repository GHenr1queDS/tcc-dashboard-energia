import plotly.graph_objects as go
import pytest

from tcc_energia.chart_palettes import (
    CHART_PALETTES,
    apply_chart_palette,
    chart_series_color,
    with_opacity,
)


def test_paul_tol_bright_preserves_published_colors_and_order():
    assert CHART_PALETTES["Daltonismo (Paul Tol)"] == (
        "#4477AA",
        "#EE6677",
        "#228833",
        "#CCBB44",
        "#66CCEE",
        "#AA3377",
        "#BBBBBB",
    )


@pytest.mark.parametrize("palette", list(CHART_PALETTES))
def test_groups_keep_colors_across_scatter_centroids_and_bars(palette):
    figure = go.Figure(
        [
            go.Scatter(x=[1], y=[2], name="Grupo 1"),
            go.Scatter(x=[2], y=[3], text=["Grupo 1"], legendgroup="Grupo 1", showlegend=False),
            go.Bar(x=["Grupo 1"], y=[4], name="Grupo 1"),
            go.Scatterpolar(r=[20, 50, 70], theta=["A", "B", "C"], name="Grupo 1", fill="toself"),
        ]
    )
    apply_chart_palette(figure, palette, light_mode=True)
    assert all(t.marker.color == CHART_PALETTES[palette][1] for t in figure.data)


def test_tables_and_reference_lines_keep_original_colors():
    table = go.Figure(
        go.Table(header={"values": ["A"], "fill_color": "blue"}, cells={"values": [[1]]})
    )
    before = table.to_json()
    apply_chart_palette(table, "Terrosas", light_mode=True)
    assert table.to_json() == before
    plot = go.Figure(go.Scatter(x=[1], y=[1]))
    plot.add_hline(y=0, line_color="red")
    apply_chart_palette(plot, "Terrosas", light_mode=False)
    assert plot.layout.shapes[0].line.color == "red"


def test_continuous_color_values_and_midpoint_are_preserved():
    fig = go.Figure(
        go.Bar(x=[1, 2], y=[-3, 4], marker={"color": [-3, 4], "coloraxis": "coloraxis"})
    )
    fig.update_layout(coloraxis={"cmid": 0})
    apply_chart_palette(fig, "Alto contraste", light_mode=True)
    assert list(fig.data[0].marker.color) == [-3, 4]
    assert fig.layout.coloraxis.cmid == 0


def test_band_matches_forecast_and_keeps_transparency():
    fig = go.Figure(
        [
            go.Scatter(x=[1], y=[2], fill="tonexty", name="Intervalo empírico de 90%"),
            go.Scatter(x=[1], y=[1], name="Random Forest"),
        ]
    )
    apply_chart_palette(fig, "Terrosas", light_mode=True)
    assert fig.data[0].fillcolor == with_opacity(fig.data[1].line.color, 0.18)
    assert chart_series_color("Random Forest", "Terrosas") == CHART_PALETTES["Terrosas"][0]


def test_band_matches_seasonal_model_when_recommended():
    fig = go.Figure(
        [
            go.Scatter(x=[1], y=[2], fill="tonexty", name="Intervalo empírico de 90%"),
            go.Scatter(x=[1], y=[1], name="Sazonal 168h"),
        ]
    )
    apply_chart_palette(fig, "Alto contraste", light_mode=True)
    assert fig.data[0].fillcolor == with_opacity(fig.data[1].line.color, 0.18)
