from __future__ import annotations

import pandas as pd


def sample_valid_regimes(data: pd.DataFrame, max_rows: int = 3000) -> pd.DataFrame:
    """Remove regimes ausentes e limita a amostra sem exceder a população."""
    if "regime_operacional" not in data:
        return data.copy()
    valid = data.dropna(subset=["regime_operacional"]).copy()
    if len(valid) <= max_rows:
        return valid
    return valid.sample(n=max_rows, random_state=42)


def summarize_interchange_behavior(data: pd.DataFrame, dominance_threshold: float = 0.60) -> pd.DataFrame:
    """Resume o sentido do intercâmbio sem confundir saldo médio com predominância temporal."""
    required = {"id_subsistema", "saldo_intercambio_mw"}
    if not required.issubset(data.columns):
        return pd.DataFrame()
    valid = data.dropna(subset=["id_subsistema", "saldo_intercambio_mw"]).copy()
    if valid.empty:
        return pd.DataFrame()
    valid["hora_importadora"] = valid["saldo_intercambio_mw"] > 0
    valid["hora_exportadora"] = valid["saldo_intercambio_mw"] < 0
    summary = valid.groupby("id_subsistema").agg(
        saldo_intercambio_medio_mw=("saldo_intercambio_mw", "mean"),
        saldo_intercambio_mediano_mw=("saldo_intercambio_mw", "median"),
        horas_analisadas=("saldo_intercambio_mw", "size"),
        fracao_horas_importadoras=("hora_importadora", "mean"),
        fracao_horas_exportadoras=("hora_exportadora", "mean"),
    ).reset_index()
    summary["horas_importadoras_pct"] = 100 * summary["fracao_horas_importadoras"]
    summary["horas_exportadoras_pct"] = 100 * summary["fracao_horas_exportadoras"]

    def classify(row: pd.Series) -> str:
        if row["fracao_horas_importadoras"] >= dominance_threshold:
            return "Predominantemente importador"
        if row["fracao_horas_exportadoras"] >= dominance_threshold:
            return "Predominantemente exportador"
        return "Bidirecional/alternante"

    summary["comportamento"] = summary.apply(classify, axis=1)
    return summary.drop(columns=["fracao_horas_importadoras", "fracao_horas_exportadoras"])
