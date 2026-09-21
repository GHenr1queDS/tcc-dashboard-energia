from __future__ import annotations

import pandas as pd

from tcc_energia.pipeline import ONSClient, build_interchange, build_micro


def test_catalog_deduplicates_identical_resource_urls(monkeypatch):
    resources = [
        {"name": "Geracao-2026-01", "format": "CSV", "url": "https://example.test/a_2026_01.csv"},
        {"name": "Geracao-2026-01", "format": "CSV", "url": "https://example.test/a_2026_01.csv"},
    ]
    # O teste não baixa arquivos; uma pasta temporária do Windows é desnecessária
    # e pode estar bloqueada por políticas corporativas ou permissões locais.
    client = ONSClient(raw_dir="tests")
    monkeypatch.setattr(client, "dataset_metadata", lambda _: {"resources": resources})
    _, selected = client.csv_resources("geracao", [2026])
    assert len(selected) == 1


def test_micro_preserves_missing_generation_instead_of_zero():
    carga = pd.DataFrame({
        "id_subsistema": ["SE", "SE"],
        "nom_subsistema": ["SE", "SE"],
        "din_instante": ["2026-01-01 00:00", "2026-01-01 01:00"],
        "val_cargaenergiahomwmed": [1000, 1100],
    })
    cmo = pd.DataFrame({
        "id_subsistema": ["SE", "SE"],
        "din_instante": ["2026-01-01 00:00", "2026-01-01 01:00"],
        "val_cmo": [50, 55],
    })
    geracao = pd.DataFrame({
        "id_subsistema": ["SE", "SE"],
        "din_instante": ["2026-01-01 00:00", "2026-01-01 00:00"],
        "nom_tipousina": ["HIDROELÉTRICA", "HIDROELÉTRICA"],
        "val_geracao": [500, 400],
    })
    result = build_micro(carga, cmo, geracao)
    second_hour = result.iloc[1]
    assert result.iloc[0]["Hidroelétrica"] == 900
    assert pd.isna(second_hour["Hidroelétrica"])
    assert not bool(second_hour["geracao_disponivel"])


def test_interchange_aggregates_imports_exports_and_preserves_system_balance():
    flows = pd.DataFrame(
        {
            "din_instante": ["2026-01-01 00:00"] * 2,
            "id_subsistema_origem": ["N", "NE"],
            "id_subsistema_destino": ["NE", "SE"],
            "val_intercambiomwmed": [100.0, 40.0],
            "val_intercambioprogmwmed": [90.0, 50.0],
        }
    )
    result = build_interchange(flows).set_index("id_subsistema")
    assert result.loc["N", "exportacao_mw"] == 100.0
    assert result.loc["NE", "importacao_mw"] == 100.0
    assert result.loc["NE", "exportacao_mw"] == 40.0
    assert result.loc["NE", "saldo_intercambio_mw"] == 60.0
    assert result.loc["SE", "saldo_intercambio_mw"] == 40.0
    assert abs(result["saldo_intercambio_mw"].sum()) < 1e-9


def test_negative_interchange_reverses_effective_flow_direction():
    flows = pd.DataFrame(
        {
            "din_instante": ["2025-01-01 00:00"],
            "id_subsistema_origem": ["SE"],
            "id_subsistema_destino": ["S"],
            "val_intercambiomwmed": [-500.0],
            "val_intercambioprogmwmed": [400.0],
        }
    )
    result = build_interchange(flows).set_index("id_subsistema")
    assert result.loc["SE", "importacao_mw"] == 500.0
    assert result.loc["S", "exportacao_mw"] == 500.0
    assert result.loc["SE", "exportacao_programada_mw"] == 400.0
    assert result.loc["S", "importacao_programada_mw"] == 400.0


def test_micro_merges_interchange_by_hour_and_subsystem():
    carga = pd.DataFrame({
        "id_subsistema": ["SE"],
        "nom_subsistema": ["SUDESTE"],
        "din_instante": ["2026-01-01 00:00"],
        "val_cargaenergiahomwmed": [1000.0],
    })
    cmo = pd.DataFrame({
        "id_subsistema": ["SE"],
        "din_instante": ["2026-01-01 00:00"],
        "val_cmo": [50.0],
    })
    flows = pd.DataFrame({
        "din_instante": ["2026-01-01 00:00"],
        "id_subsistema_origem": ["N"],
        "id_subsistema_destino": ["SE"],
        "val_intercambiomwmed": [300.0],
        "val_intercambioprogmwmed": [250.0],
    })
    result = build_micro(carga, cmo, None, flows)
    assert result.iloc[0]["importacao_mw"] == 300.0
    assert result.iloc[0]["exportacao_mw"] == 0.0
    assert result.iloc[0]["saldo_intercambio_mw"] == 300.0
    assert bool(result.iloc[0]["intercambio_disponivel"])
