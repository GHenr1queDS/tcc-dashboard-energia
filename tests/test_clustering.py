from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import timedelta

from tcc_energia.clustering import add_electrical_indicators, cluster_by_subsystem


def synthetic_regimes() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    pieces = []
    for subsystem, scale in (("SE", 1.0), ("N", 0.4)):
        for regime, (load, cmo) in enumerate(((1000, 40), (1500, 100), (2100, 250))):
            size = 120
            pieces.append(pd.DataFrame({
                "id_subsistema": subsystem,
                "nom_subsistema": subsystem,
                "din_instante": pd.date_range("2025-01-01", periods=size, freq="h") + timedelta(days=regime * 10),
                "val_cargaenergiahomwmed": rng.normal(load * scale, 20, size),
                "val_cmo": rng.normal(cmo, 4, size),
            }))
    return pd.concat(pieces, ignore_index=True)


def test_electrical_indicators_do_not_call_balance_reserve():
    result = add_electrical_indicators(synthetic_regimes())
    assert "fator_carga_observado" in result
    assert "rampa_carga_mw_h" in result
    assert not any("reserva" in column for column in result.columns)


def test_regional_clustering_selects_and_labels_clusters():
    artifacts = cluster_by_subsystem(synthetic_regimes(), 2, 4)
    assert artifacts.clustered_data["regime_operacional"].notna().mean() > 0.95
    assert artifacts.validation.groupby("id_subsistema")["k_selecionado"].nunique().max() == 1
    assert (artifacts.validation["menor_cluster_pct"] > 0).all()
    assert "GLOBAL" in set(artifacts.validation["id_subsistema"])
