from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcc_energia.forecasting import (
    FEATURE_COLUMNS,
    _temporal_folds,
    prepare_load_series,
    regression_metrics,
    supervised_frame,
)


def main() -> None:
    data_path = ROOT / "dados_locais/matriz_micro.csv"
    backtest_path = ROOT / "dados_locais/artefatos/backtest_previsao.csv"
    output = ROOT / "dados_locais/experimentos/regressao_linear"
    data = pd.read_csv(data_path)
    saved = pd.read_csv(backtest_path, parse_dates=["din_instante"])
    predictions, metrics, folds = [], [], []

    for subsystem in sorted(data["id_subsistema"].unique()):
        frame = supervised_frame(prepare_load_series(data, subsystem))
        regional = []
        for fold, train, test in _temporal_folds(frame, 4, 168, 504):
            reference = saved.loc[
                saved["id_subsistema"].eq(subsystem) & saved["fold"].eq(fold)
            ].sort_values("din_instante")
            if not pd.DatetimeIndex(reference["din_instante"]).equals(test.index):
                raise ValueError(f"Datas de teste incompatíveis: {subsystem}, janela {fold}.")
            for stored, current in (
                ("real_mw", "real_mw"),
                ("Persistência 24h", "persistencia_24h"),
                ("Sazonal 168h", "sazonal_168h"),
                ("Média 24h/168h", "media_sazonal"),
            ):
                np.testing.assert_allclose(reference[stored], test[current], rtol=1e-12)

            model = make_pipeline(StandardScaler(), LinearRegression())
            start = perf_counter()
            model.fit(train[list(FEATURE_COLUMNS)], train["real_mw"])
            fit_seconds = perf_counter() - start
            result = reference.copy()
            result["Regressão linear"] = model.predict(test[list(FEATURE_COLUMNS)])
            regional.append(result)
            for name in ("Regressão linear", "Random Forest"):
                folds.append(
                    {
                        "id_subsistema": subsystem,
                        "fold": fold,
                        "modelo": name,
                        "treinamento": len(train),
                        "teste": len(test),
                        **regression_metrics(result["real_mw"], result[name]),
                        "ajuste_linear_segundos": (
                            fit_seconds if name == "Regressão linear" else None
                        ),
                    }
                )

        combined = pd.concat(regional, ignore_index=True)
        predictions.append(combined)
        for name in (
            "Regressão linear",
            "Random Forest",
            "Persistência 24h",
            "Sazonal 168h",
            "Média 24h/168h",
        ):
            metrics.append(
                {
                    "id_subsistema": subsystem,
                    "modelo": name,
                    "amostras": len(combined),
                    **regression_metrics(combined["real_mw"], combined[name]),
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(metrics)
    table.to_csv(output / "metricas.csv", index=False)
    pd.DataFrame(folds).to_csv(output / "metricas_por_janela.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "previsoes.csv", index=False)
    metadata = {
        "modelo": "StandardScaler e LinearRegression, ajustados somente no treinamento",
        "comparacao_rf": "Previsões originais preservadas do backtesting, sem retreinamento",
        "atributos": list(FEATURE_COLUMNS),
        "janelas": 4,
        "horas_por_teste": 168,
        "sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (data_path, backtest_path)
        },
    }
    (output / "configuracao.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResultados separados em: {output}")


if __name__ == "__main__":
    main()
