import numpy as np
import pandas as pd

from tcc_energia.interchange import add_interchange_deviation
from tcc_energia.pipeline import build_interchange


def test_relative_deviation_uses_absolute_programmed_balance():
    data = pd.DataFrame(
        {
            "saldo_intercambio_mw": [1200, -800, 200, 200, 200, 0.002],
            "saldo_intercambio_programado_mw": [1000, -1000, 0, np.nan, 0, 0.001],
        }
    )
    result = add_interchange_deviation(data)
    np.testing.assert_allclose(result["desvio_intercambio_pct"].iloc[:2], [20, 20])
    assert result["desvio_intercambio_pct"].iloc[2:5].isna().all()
    assert result["desvio_intercambio_pct"].iloc[5] == 100
    assert result["desvio_intercambio_mw"].iloc[2] == 200
    assert pd.isna(result["desvio_intercambio_mw"].iloc[3])


def test_missing_programming_stays_missing_and_verified_flow_is_preserved():
    flows = pd.DataFrame(
        {
            "din_instante": ["2025-01-01"],
            "id_subsistema_origem": ["N"],
            "id_subsistema_destino": ["SE"],
            "val_intercambiomwmed": [100],
        }
    )
    result = build_interchange(flows).set_index("id_subsistema")
    assert result.loc["SE", "importacao_mw"] == 100
    assert result.loc["SE", "exportacao_mw"] == 0
    assert result["saldo_intercambio_programado_mw"].isna().all()
    assert result["desvio_intercambio_mw"].isna().all()
    assert not result["intercambio_programado_disponivel"].any()


def test_partial_programming_is_marked_unavailable_for_affected_subsystem():
    flows = pd.DataFrame(
        {
            "din_instante": ["2026-01-01", "2026-01-01"],
            "id_subsistema_origem": ["N", "NE"],
            "id_subsistema_destino": ["SE", "SE"],
            "val_intercambiomwmed": [100, 200],
            "val_intercambioprogmwmed": [90, np.nan],
        }
    )
    result = build_interchange(flows).set_index("id_subsistema")
    assert result.loc["SE", "saldo_intercambio_mw"] == 300
    assert pd.isna(result.loc["SE", "saldo_intercambio_programado_mw"])
    assert result.loc["N", "saldo_intercambio_programado_mw"] == -90
