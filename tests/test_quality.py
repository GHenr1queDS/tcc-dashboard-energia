from __future__ import annotations

import pandas as pd

from tcc_energia.quality import audit_dataframe, validate_required_columns


def test_quality_detects_missing_duplicate_negative_and_gap():
    data = pd.DataFrame(
        {
            "id_subsistema": ["SE", "SE", "SE", "SE"],
            "din_instante": ["2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 01:00", "2026-01-01 04:00"],
            "carga": [100.0, None, -1.0, 105.0],
        }
    )
    report = audit_dataframe(
        data,
        "teste",
        key_columns=("id_subsistema", "din_instante"),
        numeric_nonnegative=("carga",),
        expected_frequency_minutes=60,
        now=pd.Timestamp("2026-01-01 05:00", tz="UTC"),
    )
    assert report.duplicate_keys == 1
    assert report.missing_by_column["carga"] == 1
    assert report.negative_by_column["carga"] == 1
    assert report.gaps_by_subsystem["SE"] == 2
    assert report.quality_score < 100


def test_required_columns_raise_clear_error():
    try:
        validate_required_columns(pd.DataFrame({"a": [1]}), ("a", "b"), "base")
    except ValueError as error:
        assert "b" in str(error)
    else:
        raise AssertionError("Era esperado ValueError")

