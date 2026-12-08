from __future__ import annotations

import pandas as pd


def add_interchange_deviation(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    programmed = result["saldo_intercambio_programado_mw"]
    result["intercambio_programado_disponivel"] = programmed.notna()
    result["desvio_intercambio_mw"] = result["saldo_intercambio_mw"] - programmed
    denominator = programmed.abs().where(programmed.ne(0))
    result["desvio_intercambio_pct"] = 100 * result["desvio_intercambio_mw"] / denominator
    return result
