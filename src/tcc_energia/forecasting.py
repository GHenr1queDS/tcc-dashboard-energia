from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import pi
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "val_cargaenergiahomwmed"
FEATURE_COLUMNS = (
    "hora_sin",
    "hora_cos",
    "semana_sin",
    "semana_cos",
    "ano_sin",
    "ano_cos",
    "fim_semana",
    "carga_lag_24h",
    "carga_lag_48h",
    "carga_lag_168h",
    "media_24h_disponivel",
    "desvio_24h_disponivel",
    "media_168h_disponivel",
    "desvio_168h_disponivel",
)


@dataclass
class ForecastArtifacts:
    subsystem: str
    model: RandomForestRegressor
    linear_model: Pipeline
    residual_quantile: float
    metrics: pd.DataFrame
    backtest_predictions: pd.DataFrame
    future_predictions: pd.DataFrame
    feature_importance: pd.DataFrame
    training_start: str
    training_end: str
    training_rows: int
    champion_model: str


def _safe_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = np.abs(actual) > 1e-9
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def _smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    mask = denominator > 1e-9
    if not mask.any():
        return float("nan")
    return float(np.mean(200 * np.abs(predicted[mask] - actual[mask]) / denominator[mask]))


def regression_metrics(actual: Iterable[float], predicted: Iterable[float]) -> dict[str, float]:
    y = np.asarray(list(actual), dtype=float)
    y_hat = np.asarray(list(predicted), dtype=float)
    valid = np.isfinite(y) & np.isfinite(y_hat)
    y, y_hat = y[valid], y_hat[valid]
    if not len(y):
        return {name: float("nan") for name in ("mae_mw", "rmse_mw", "mape_pct", "smape_pct", "r2")}
    return {
        "mae_mw": float(mean_absolute_error(y, y_hat)),
        "rmse_mw": float(mean_squared_error(y, y_hat) ** 0.5),
        "mape_pct": _safe_mape(y, y_hat),
        "smape_pct": _smape(y, y_hat),
        "r2": float(r2_score(y, y_hat)) if len(y) > 1 else float("nan"),
    }


def prepare_load_series(data: pd.DataFrame, subsystem: str) -> pd.Series:
    required = {"din_instante", "id_subsistema", TARGET}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Colunas ausentes para previsão: {sorted(missing)}")
    frame = data.loc[
        data["id_subsistema"].astype(str) == str(subsystem), ["din_instante", TARGET]
    ].copy()
    frame["din_instante"] = pd.to_datetime(frame["din_instante"], errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame.dropna().sort_values("din_instante").drop_duplicates("din_instante", keep="last")
    if frame.empty:
        raise ValueError(f"Sem dados de carga para o subsistema {subsystem}.")
    series = frame.set_index("din_instante")[TARGET].asfreq("1h")
    return series


def make_features(series: pd.Series, timestamps: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Cria atributos de previsão D+1 usando somente informação disponível 24 h antes."""
    if timestamps is None:
        timestamps = pd.DatetimeIndex(series.index)
    timestamps = pd.DatetimeIndex(timestamps)
    extended_index = series.index.union(timestamps).sort_values()
    extended_series = series.reindex(extended_index)
    result = pd.DataFrame(index=timestamps)
    result["hora_sin"] = np.sin(2 * pi * timestamps.hour / 24)
    result["hora_cos"] = np.cos(2 * pi * timestamps.hour / 24)
    result["semana_sin"] = np.sin(2 * pi * timestamps.dayofweek / 7)
    result["semana_cos"] = np.cos(2 * pi * timestamps.dayofweek / 7)
    result["ano_sin"] = np.sin(2 * pi * timestamps.dayofyear / 365.25)
    result["ano_cos"] = np.cos(2 * pi * timestamps.dayofyear / 365.25)
    result["fim_semana"] = (timestamps.dayofweek >= 5).astype(int)

    for lag in (24, 48, 168):
        lookup = timestamps - timedelta(hours=lag)
        result[f"carga_lag_{lag}h"] = extended_series.reindex(lookup).to_numpy()

    available = extended_series.shift(24)
    for window in (24, 168):
        rolling = available.rolling(window, min_periods=max(12, window // 2))
        result[f"media_{window}h_disponivel"] = rolling.mean().reindex(timestamps).to_numpy()
        result[f"desvio_{window}h_disponivel"] = rolling.std().reindex(timestamps).to_numpy()
    return result


def supervised_frame(series: pd.Series) -> pd.DataFrame:
    features = make_features(series)
    features["real_mw"] = series.reindex(features.index)
    features["persistencia_24h"] = features["carga_lag_24h"]
    features["sazonal_168h"] = features["carga_lag_168h"]
    features["media_sazonal"] = features[["carga_lag_24h", "carga_lag_168h"]].mean(axis=1)
    return features.dropna(subset=[*FEATURE_COLUMNS, "real_mw"])


def _new_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        max_features=0.8,
        n_jobs=-1,
        random_state=42,
    )


def _new_linear_model() -> Pipeline:
    return make_pipeline(StandardScaler(), LinearRegression())


def _temporal_folds(frame: pd.DataFrame, n_splits: int, test_hours: int, min_train_hours: int):
    available_test = len(frame) - min_train_hours
    possible = max(0, available_test // test_hours)
    splits = min(n_splits, possible)
    if splits < 2:
        raise ValueError(
            f"Histórico insuficiente para backtesting: {len(frame)} linhas úteis; "
            f"necessário ao menos {min_train_hours + 2 * test_hours}."
        )
    first_test = len(frame) - splits * test_hours
    for fold in range(splits):
        start = first_test + fold * test_hours
        end = start + test_hours
        yield fold + 1, frame.iloc[:start], frame.iloc[start:end]


def backtest_forecast(
    series: pd.Series,
    *,
    n_splits: int = 4,
    test_hours: int = 7 * 24,
    min_train_hours: int = 21 * 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = supervised_frame(series)
    predictions: list[pd.DataFrame] = []
    for fold, train, test in _temporal_folds(frame, n_splits, test_hours, min_train_hours):
        model = _new_model()
        model.fit(train[list(FEATURE_COLUMNS)], train["real_mw"])
        linear_model = _new_linear_model()
        linear_model.fit(train[list(FEATURE_COLUMNS)], train["real_mw"])
        fold_result = pd.DataFrame(
            {
                "din_instante": test.index,
                "fold": fold,
                "real_mw": test["real_mw"].to_numpy(),
                "Random Forest": model.predict(test[list(FEATURE_COLUMNS)]),
                "Regressão linear": linear_model.predict(test[list(FEATURE_COLUMNS)]),
                "Persistência 24h": test["persistencia_24h"].to_numpy(),
                "Sazonal 168h": test["sazonal_168h"].to_numpy(),
                "Média 24h/168h": test["media_sazonal"].to_numpy(),
            }
        )
        predictions.append(fold_result)
    backtest = pd.concat(predictions, ignore_index=True)
    metric_rows: list[dict] = []
    for model_name in (
        "Random Forest",
        "Regressão linear",
        "Persistência 24h",
        "Sazonal 168h",
        "Média 24h/168h",
    ):
        values = regression_metrics(backtest["real_mw"], backtest[model_name])
        metric_rows.append({"modelo": model_name, **values, "amostras": len(backtest)})
    metrics = pd.DataFrame(metric_rows).sort_values("mae_mw").reset_index(drop=True)
    return metrics, backtest


def train_forecast(
    data: pd.DataFrame, subsystem: str, horizon_hours: int = 24
) -> ForecastArtifacts:
    series = prepare_load_series(data, subsystem)
    metrics, backtest = backtest_forecast(series)
    frame = supervised_frame(series)

    model = _new_model()
    model.fit(frame[list(FEATURE_COLUMNS)], frame["real_mw"])
    linear_model = _new_linear_model()
    linear_model.fit(frame[list(FEATURE_COLUMNS)], frame["real_mw"])
    future_index = pd.date_range(
        series.dropna().index.max() + timedelta(hours=1), periods=horizon_hours, freq="1h"
    )
    future_features = make_features(series, future_index)
    if future_features[list(FEATURE_COLUMNS)].isna().any(axis=None):
        raise ValueError("Há lacunas recentes que impedem a previsão das próximas 24 horas.")
    rf_prediction = model.predict(future_features[list(FEATURE_COLUMNS)])
    champion_model = str(metrics.iloc[0]["modelo"])
    candidate_predictions = {
        "Random Forest": rf_prediction,
        "Regressão linear": linear_model.predict(future_features[list(FEATURE_COLUMNS)]),
        "Persistência 24h": future_features["carga_lag_24h"].to_numpy(),
        "Sazonal 168h": future_features["carga_lag_168h"].to_numpy(),
        "Média 24h/168h": future_features[["carga_lag_24h", "carga_lag_168h"]]
        .mean(axis=1)
        .to_numpy(),
    }
    predicted = candidate_predictions[champion_model]
    residual_quantile = float(
        np.quantile(np.abs(backtest["real_mw"] - backtest[champion_model]), 0.9)
    )
    future = pd.DataFrame(
        {
            "id_subsistema": subsystem,
            "din_instante": future_index,
            "modelo_recomendado": champion_model,
            "previsao_mw": predicted,
            "previsao_random_forest_mw": candidate_predictions["Random Forest"],
            "previsao_regressao_linear_mw": candidate_predictions["Regressão linear"],
            "previsao_persistencia_24h_mw": candidate_predictions["Persistência 24h"],
            "previsao_sazonal_168h_mw": candidate_predictions["Sazonal 168h"],
            "previsao_media_sazonal_mw": candidate_predictions["Média 24h/168h"],
            "limite_inferior_90_mw": np.maximum(0, predicted - residual_quantile),
            "limite_superior_90_mw": predicted + residual_quantile,
        }
    )
    importance = pd.DataFrame(
        {"variavel": FEATURE_COLUMNS, "importancia": model.feature_importances_}
    ).sort_values("importancia", ascending=False)
    return ForecastArtifacts(
        subsystem=subsystem,
        model=model,
        linear_model=linear_model,
        residual_quantile=residual_quantile,
        metrics=metrics,
        backtest_predictions=backtest.assign(id_subsistema=subsystem),
        future_predictions=future,
        feature_importance=importance.assign(id_subsistema=subsystem),
        training_start=pd.Timestamp(frame.index.min()).isoformat(),
        training_end=pd.Timestamp(frame.index.max()).isoformat(),
        training_rows=len(frame),
        champion_model=champion_model,
    )
