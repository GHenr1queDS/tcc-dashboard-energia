from __future__ import annotations

import pandas as pd

from tcc_energia.pipeline import ONSClient, build_micro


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
