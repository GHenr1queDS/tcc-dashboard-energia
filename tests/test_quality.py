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


def test_informational_negative_is_preserved_without_score_penalty():
    data = pd.DataFrame(
        {
            "id_subsistema": ["NE", "NE"],
            "din_instante": ["2026-01-01 00:00", "2026-01-01 01:00"],
            "val_cmo": [-20.0, 50.0],
        }
    )
    report = audit_dataframe(
        data,
        "teste_cmo",
        numeric_negative_informational=("val_cmo",),
        expected_frequency_minutes=60,
        now=pd.Timestamp("2026-01-01 02:00", tz="UTC"),
    )
    assert report.informational_negative_by_column["val_cmo"] == 1
    assert report.negative_by_column == {}
    assert report.quality_score == 100
    assert any("preservados como ocorrências operacionais" in warning for warning in report.warnings)


def test_structural_missing_is_not_applicable_and_does_not_penalize_score():
    data = pd.DataFrame(
        {
            "id_subsistema": ["SE", "N", "NE", "S"],
            "din_instante": pd.date_range("2026-01-01", periods=4, freq="h"),
            "Nuclear": [1000.0, None, None, None],
            "indicador_derivado": [None, None, None, None],
        }
    )
    report = audit_dataframe(
        data,
        "teste_aplicabilidade",
        assessed_columns=("id_subsistema", "din_instante", "Nuclear"),
        applicable_subsystems_by_column={"Nuclear": ("SE",)},
        now=pd.Timestamp("2026-01-01 04:00", tz="UTC"),
    )
    assert report.missing_by_column["Nuclear"] == 3
    assert report.not_applicable_by_column["Nuclear"] == 3
    assert report.actionable_missing_by_column["Nuclear"] == 0
    assert "indicador_derivado" not in report.assessed_columns
    assert report.quality_score == 100
