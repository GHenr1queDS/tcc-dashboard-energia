from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tcc_energia.clustering import cluster_by_subsystem
from tcc_energia.config import ARTIFACT_DIR, DATA_DIR
from tcc_energia.forecasting import train_forecast
from tcc_energia.pipeline import GENERATION_TYPES, collect_and_build, write_json
from tcc_energia.quality import audit_dataframe


def gerar_artefatos(
    macro: pd.DataFrame, micro: pd.DataFrame, quality: dict, manifest: dict
) -> None:
    print("Calculando indicadores elétricos e regimes operacionais regionalizados...")
    clusters = cluster_by_subsystem(micro)
    micro = clusters.clustered_data

    print("Executando backtesting temporal e treinando modelos de previsão D+1...")
    forecast_metrics, backtests, futures, importances, model_metadata = [], [], [], [], []
    for subsystem in sorted(micro["id_subsistema"].dropna().astype(str).unique()):
        artifacts = train_forecast(micro, subsystem)
        joblib.dump(artifacts.model, ARTIFACT_DIR / f"random_forest_{subsystem}.joblib")
        joblib.dump(artifacts.linear_model, ARTIFACT_DIR / f"regressao_linear_{subsystem}.joblib")
        forecast_metrics.append(artifacts.metrics.assign(id_subsistema=subsystem))
        backtests.append(artifacts.backtest_predictions)
        futures.append(artifacts.future_predictions)
        importances.append(artifacts.feature_importance)
        model_metadata.append(
            {
                "id_subsistema": subsystem,
                "training_start": artifacts.training_start,
                "training_end": artifacts.training_end,
                "training_rows": artifacts.training_rows,
                "interval_90_residual_mw": artifacts.residual_quantile,
                "champion_model": artifacts.champion_model,
            }
        )

    macro.to_csv(DATA_DIR / "matriz_macro.csv", index=False)
    micro.to_csv(DATA_DIR / "matriz_micro.csv", index=False)
    clusters.validation.to_csv(ARTIFACT_DIR / "validacao_clusters.csv", index=False)
    clusters.centroids.to_csv(ARTIFACT_DIR / "centroides_clusters.csv", index=False)
    pd.concat(forecast_metrics, ignore_index=True).to_csv(
        ARTIFACT_DIR / "metricas_previsao.csv", index=False
    )
    pd.concat(backtests, ignore_index=True).to_csv(
        ARTIFACT_DIR / "backtest_previsao.csv", index=False
    )
    pd.concat(futures, ignore_index=True).to_csv(ARTIFACT_DIR / "previsao_24h.csv", index=False)
    pd.concat(importances, ignore_index=True).to_csv(
        ARTIFACT_DIR / "importancia_variaveis.csv", index=False
    )
    write_json(ARTIFACT_DIR / "qualidade_dados.json", quality)
    write_json(ARTIFACT_DIR / "manifesto_fontes.json", manifest)
    write_json(ARTIFACT_DIR / "metadados_modelos.json", model_metadata)
    print(f"Concluído. Artefatos gravados em {ARTIFACT_DIR}")


def processar(
    start_year: int, end_year: int, force: bool = False, reuse_existing: bool = False
) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if reuse_existing:
        print("Reutilizando as matrizes locais sem refazer a coleta.")
        macro = pd.read_csv(DATA_DIR / "matriz_macro.csv")
        micro = pd.read_csv(DATA_DIR / "matriz_micro.csv")
        quality = {
            "macro": audit_dataframe(
                macro,
                "matriz_macro",
                assessed_columns=(
                    "id_subsistema",
                    "din_instante",
                    "val_cargaenergiamwmed",
                    "val_cmomediasemanal",
                ),
                numeric_nonnegative=("val_cargaenergiamwmed",),
                numeric_negative_informational=("val_cmomediasemanal",),
                expected_frequency_minutes=1440,
            ).to_dict(),
            "micro": audit_dataframe(
                micro,
                "matriz_micro",
                assessed_columns=(
                    "id_subsistema",
                    "din_instante",
                    "val_cargaenergiahomwmed",
                    "val_cmo",
                    *GENERATION_TYPES,
                    "importacao_mw",
                    "exportacao_mw",
                    "saldo_intercambio_mw",
                ),
                applicable_subsystems_by_column={"Nuclear": ("SE",)},
                numeric_nonnegative=("val_cargaenergiahomwmed", *GENERATION_TYPES),
                numeric_negative_informational=("val_cmo",),
                expected_frequency_minutes=60,
            ).to_dict(),
        }
        quality["micro"]["warnings"].append(
            "Matrizes locais reutilizadas; a coleta do ONS não foi refeita nesta execução."
        )
        manifest = {
            "mode": "reuse_existing",
            "warning": "Esta execução reutilizou as matrizes locais; consulte o manifesto da coleta original para a rastreabilidade das fontes.",
        }
    else:
        print(f"Coletando e validando dados do ONS: {start_year}–{end_year}")
        macro, micro, quality, manifest = collect_and_build(start_year, end_year, force=force)
    gerar_artefatos(macro, micro, quality, manifest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline reproduzível do TCC – dados abertos do ONS."
    )
    parser.add_argument("--start-year", type=int, default=max(2020, datetime.now().year - 3))
    parser.add_argument("--end-year", type=int, default=datetime.now().year)
    parser.add_argument(
        "--force", action="store_true", help="Baixa novamente arquivos já armazenados."
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Gera modelos com as matrizes locais, sem download.",
    )
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year deve ser menor ou igual a --end-year")
    return args


if __name__ == "__main__":
    options = parse_args()
    processar(options.start_year, options.end_year, options.force, options.reuse_existing)
