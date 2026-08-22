from __future__ import annotations

import pandas as pd

from tcc_energia.dashboard_utils import sample_valid_regimes


def test_sample_uses_valid_population_size_after_dropping_missing_regimes():
    data = pd.DataFrame(
        {
            "regime_operacional": ["Baixa solicitação", None, None],
            "valor": [1, 2, 3],
        }
    )
    result = sample_valid_regimes(data, max_rows=3)
    assert len(result) == 1
    assert result.iloc[0]["valor"] == 1


def test_sample_limits_large_valid_population():
    data = pd.DataFrame({"regime_operacional": ["Regime"] * 10})
    assert len(sample_valid_regimes(data, max_rows=4)) == 4
