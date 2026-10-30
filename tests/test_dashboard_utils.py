from __future__ import annotations

import pandas as pd

from tcc_energia.dashboard_utils import (
    format_quality_datetime,
    humanize_quality_text,
    quality_column_label,
    quality_dataset_label,
    sample_valid_regimes,
    summarize_nuclear_by_semester,
    summarize_interchange_behavior,
)


def test_sample_uses_valid_population_size_after_dropping_missing_regimes():
    data = pd.DataFrame(
        {
            "regime_operacional": ["Baixa solicitação", None, None],
            "valor": [1, 2, 3],
        }
    )
    result = sample_valid_regimes(data, max_rows=3)
    assert len(result) == 1
    assert result.iloc[0]["valor"] == 1


def test_sample_limits_large_valid_population():
    data = pd.DataFrame({"regime_operacional": ["Regime"] * 10})
    assert len(sample_valid_regimes(data, max_rows=4)) == 4


def test_interchange_summary_uses_frequency_not_only_average():
    data = pd.DataFrame(
        {
            "id_subsistema": ["N"] * 10 + ["NE"] * 10,
            "saldo_intercambio_mw": [1.0] * 6 + [-100.0] * 4 + [-10.0] * 8 + [5.0] * 2,
        }
    )
    result = summarize_interchange_behavior(data).set_index("id_subsistema")
    assert result.loc["N", "saldo_intercambio_medio_mw"] < 0
    assert result.loc["N", "comportamento"] == "Predominantemente importador"
    assert result.loc["NE", "comportamento"] == "Predominantemente exportador"


def test_interchange_summary_marks_alternating_behavior():
    data = pd.DataFrame(
        {"id_subsistema": ["S"] * 4, "saldo_intercambio_mw": [10.0, 20.0, -5.0, -10.0]}
    )
    result = summarize_interchange_behavior(data)
    assert result.iloc[0]["comportamento"] == "Alternante"


def test_quality_labels_hide_internal_identifiers():
    assert quality_dataset_label("matriz_macro") == "Matriz diária"
    assert quality_dataset_label("matriz_micro") == "Matriz horária"
    assert quality_column_label("val_cmo") == "CMO"
    assert quality_column_label("din_instante") == "Data e hora"
    assert humanize_quality_text("Valores negativos (val_cmo: 176)") == "Valores negativos (CMO: 176)"


def test_quality_dates_use_brazilian_format():
    value = "2026-08-17T23:00:00+00:00"
    assert format_quality_datetime(value) == "17/08/2026 23:00"
    assert format_quality_datetime(value, include_time=False) == "17/08/2026"


def test_nuclear_summary_marks_incomplete_semester():
    data = pd.DataFrame(
        {
            "din_instante": pd.to_datetime(
                ["2025-01-01 00:00", "2025-06-30 23:00", "2025-07-01 00:00", "2025-08-17 23:00"]
            ),
            "Nuclear": [1900.0, 2000.0, 1950.0, 2050.0],
            "geracao_total_mw": [40000.0, 40000.0, 40000.0, 40000.0],
        }
    )
    result = summarize_nuclear_by_semester(data)
    assert result["periodo"].tolist() == ["2025-S1", "2025-S2 (parcial)"]
    assert result["periodo_completo"].tolist() == [True, False]
    assert result.loc[0, "potencia_media_mw"] == 1950.0
