from __future__ import annotations

import pandas as pd

from tcc_energia.dashboard_utils import sample_valid_regimes, summarize_interchange_behavior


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
    assert result.iloc[0]["comportamento"] == "Bidirecional/alternante"
