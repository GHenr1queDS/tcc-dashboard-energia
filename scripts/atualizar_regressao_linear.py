from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from comparar_regressao_linear import main as compare_models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcc_energia.forecasting import (
    FEATURE_COLUMNS,
    _new_linear_model,
    make_features,
    prepare_load_series,
    supervised_frame,
)


def main() -> None:
    compare_models()
    experiment = ROOT / "dados_locais/experimentos/regressao_linear"
    artifacts = ROOT / "dados_locais/artefatos"
    data = pd.read_csv(ROOT / "dados_locais/matriz_micro.csv")
    metrics = pd.read_csv(experiment / "metricas.csv")
    backtest = pd.read_csv(experiment / "previsoes.csv")
    future = pd.read_csv(artifacts / "previsao_24h.csv", parse_dates=["din_instante"])
    metadata = json.loads((artifacts / "metadados_modelos.json").read_text(encoding="utf-8"))
    updated_future, models = [], {}
    candidate_columns = {
        "Random Forest": "previsao_random_forest_mw",
        "Regressão linear": "previsao_regressao_linear_mw",
        "Persistência 24h": "previsao_persistencia_24h_mw",
        "Sazonal 168h": "previsao_sazonal_168h_mw",
        "Média 24h/168h": "previsao_media_sazonal_mw",
    }
    for subsystem in sorted(data["id_subsistema"].unique()):
        series = prepare_load_series(data, subsystem)
        frame = supervised_frame(series)
        model = _new_linear_model()
        model.fit(frame[list(FEATURE_COLUMNS)], frame["real_mw"])
        regional = future.loc[future["id_subsistema"].eq(subsystem)].copy()
        features = make_features(series, pd.DatetimeIndex(regional["din_instante"]))
        if features[list(FEATURE_COLUMNS)].isna().any(axis=None):
            raise ValueError(f"Entradas futuras incompletas para {subsystem}.")
        regional["previsao_regressao_linear_mw"] = model.predict(features[list(FEATURE_COLUMNS)])
        regional_metrics = metrics.loc[metrics["id_subsistema"].eq(subsystem)].sort_values("mae_mw")
        champion = regional_metrics.iloc[0]["modelo"]
        regional_backtest = backtest.loc[backtest["id_subsistema"].eq(subsystem)]
        quantile = float(
            np.quantile(np.abs(regional_backtest["real_mw"] - regional_backtest[champion]), 0.9)
        )
        regional["modelo_recomendado"] = champion
        regional["previsao_mw"] = regional[candidate_columns[champion]]
        regional["limite_inferior_90_mw"] = np.maximum(0, regional["previsao_mw"] - quantile)
        regional["limite_superior_90_mw"] = regional["previsao_mw"] + quantile
        updated_future.append(regional)
        models[subsystem] = model
        entry = next(item for item in metadata if item["id_subsistema"] == subsystem)
        entry.update(champion_model=champion, interval_90_residual_mw=quantile)

    backup = ROOT / "backup" / datetime.now().strftime("antes_regressao_linear_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True)
    names = [
        "metricas_previsao.csv",
        "backtest_previsao.csv",
        "previsao_24h.csv",
        "metadados_modelos.json",
    ]
    for name in names:
        shutil.copy2(artifacts / name, backup / name)
    for path in artifacts.glob("regressao_linear_*.joblib"):
        shutil.copy2(path, backup / path.name)

    metrics.sort_values(["id_subsistema", "mae_mw"]).to_csv(artifacts / names[0], index=False)
    backtest.to_csv(artifacts / names[1], index=False)
    pd.concat(updated_future, ignore_index=True).to_csv(artifacts / names[2], index=False)
    (artifacts / names[3]).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for subsystem, model in models.items():
        joblib.dump(model, artifacts / f"regressao_linear_{subsystem}.joblib")
    print(f"Resultados do programa atualizados. Backup: {backup}")


if __name__ == "__main__":
    main()
