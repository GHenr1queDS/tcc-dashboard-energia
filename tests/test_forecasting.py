from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import timedelta

from tcc_energia.forecasting import FEATURE_COLUMNS, make_features, train_forecast


def synthetic_load(days: int = 100) -> pd.DataFrame:
    index = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    hour = index.hour.to_numpy()
    weekend = (index.dayofweek.to_numpy() >= 5).astype(float)
    load = 1000 + 180 * np.sin(2 * np.pi * (hour - 7) / 24) - 120 * weekend
    return pd.DataFrame({"id_subsistema": "SE", "din_instante": index, "val_cargaenergiahomwmed": load})


def test_future_features_use_only_values_at_least_24h_old():
    data = synthetic_load(20)
    series = data.set_index("din_instante")["val_cargaenergiahomwmed"]
    future = pd.date_range(series.index.max() + timedelta(hours=1), periods=24, freq="h")
    features = make_features(series, future)
    assert not features[list(FEATURE_COLUMNS)].isna().any(axis=None)
    assert features.iloc[0]["carga_lag_24h"] == series.loc[future[0] - timedelta(hours=24)]


def test_training_generates_backtest_baselines_and_interval():
    artifacts = train_forecast(synthetic_load(), "SE")
    assert set(artifacts.metrics["modelo"]) == {
        "Random Forest", "Persistência 24h", "Sazonal 168h", "Média 24h/168h"
    }
    assert len(artifacts.future_predictions) == 24
    assert artifacts.champion_model in set(artifacts.metrics["modelo"])
    assert artifacts.future_predictions["modelo_recomendado"].nunique() == 1
    assert (artifacts.future_predictions["limite_superior_90_mw"] >= artifacts.future_predictions["previsao_mw"]).all()
    assert artifacts.training_rows > 1000
