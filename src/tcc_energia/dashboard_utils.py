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
