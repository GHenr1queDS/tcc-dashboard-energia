from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from datetime import timedelta

from tcc_energia.forecasting import FEATURE_COLUMNS, make_features, train_forecast
from tcc_energia import forecasting


def synthetic_load(days: int = 100) -> pd.DataFrame:
    index = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    hour = index.hour.to_numpy()
    weekend = (index.dayofweek.to_numpy() >= 5).astype(float)
    load = 1000 + 180 * np.sin(2 * np.pi * (hour - 7) / 24) - 120 * weekend
    return pd.DataFrame(
        {"id_subsistema": "SE", "din_instante": index, "val_cargaenergiahomwmed": load}
    )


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
        "Random Forest",
        "Regressão linear",
        "Persistência 24h",
        "Sazonal 168h",
        "Média 24h/168h",
    }
    assert len(artifacts.future_predictions) == 24
    assert artifacts.champion_model in set(artifacts.metrics["modelo"])
    assert artifacts.future_predictions["modelo_recomendado"].nunique() == 1
    assert (
        artifacts.future_predictions["limite_superior_90_mw"]
        >= artifacts.future_predictions["previsao_mw"]
    ).all()
    assert artifacts.training_rows > 1000
    assert "Regressão linear" in artifacts.backtest_predictions
    assert artifacts.future_predictions["previsao_regressao_linear_mw"].notna().all()
    assert artifacts.champion_model == artifacts.metrics.sort_values("mae_mw").iloc[0]["modelo"]


def test_linear_winner_drives_forecast_and_interval(monkeypatch):
    monkeypatch.setattr(forecasting, "_new_model", lambda: DummyRegressor())
    monkeypatch.setattr(
        DummyRegressor, "feature_importances_", np.zeros(len(FEATURE_COLUMNS)), raising=False
    )
    data = synthetic_load()
    data["val_cargaenergiahomwmed"] += np.arange(len(data)) * 0.1
    artifacts = train_forecast(data, "SE")
    assert artifacts.champion_model == "Regressão linear"
    future = artifacts.future_predictions
    np.testing.assert_allclose(future["previsao_mw"], future["previsao_regressao_linear_mw"])
    errors = np.abs(
        artifacts.backtest_predictions["real_mw"]
        - artifacts.backtest_predictions["Regressão linear"]
    )
    assert np.isclose(artifacts.residual_quantile, np.quantile(errors, 0.9))
    assert "standardscaler" in artifacts.linear_model.named_steps
