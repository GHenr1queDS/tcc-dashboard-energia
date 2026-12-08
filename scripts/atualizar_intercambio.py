from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcc_energia.pipeline import build_interchange


def main() -> None:
    path = ROOT / "dados_locais/matriz_micro.csv"
    data = pd.read_csv(path)
    raw = sorted((ROOT / "dados_locais/brutos").glob("intercambio-nacional_*.csv"))
    if not raw:
        raise ValueError("Arquivos brutos de intercâmbio ausentes.")
    updated = build_interchange(
        pd.concat([pd.read_csv(p, sep=";") for p in raw], ignore_index=True)
    )
    updated["din_instante"] = pd.to_datetime(updated["din_instante"])
    data["din_instante"] = pd.to_datetime(data["din_instante"])
    keys = ["id_subsistema", "din_instante"]
    verified = ["importacao_mw", "exportacao_mw", "saldo_intercambio_mw"]
    columns = [
        "importacao_programada_mw",
        "exportacao_programada_mw",
        "saldo_intercambio_programado_mw",
        "desvio_intercambio_mw",
        "desvio_intercambio_pct",
        "intercambio_programado_disponivel",
    ]
    check = data[keys + verified].merge(
        updated[keys + verified], on=keys, validate="one_to_one", suffixes=("_old", "_new")
    )
    assert len(check) == len(data)
    for name in verified:
        pd.testing.assert_series_equal(
            check[name + "_old"], check[name + "_new"], check_names=False, atol=1e-8, rtol=1e-12
        )
    revised = data.drop(columns=columns, errors="ignore").merge(
        updated[keys + columns], on=keys, how="left", validate="one_to_one", sort=False
    )
    preserved = data.columns.difference(columns).tolist()
    pd.testing.assert_frame_equal(data[preserved], revised[preserved])
    backup = ROOT / "backup" / datetime.now().strftime("intercambio_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True)
    shutil.copy2(path, backup / path.name)
    metadata = {
        "sha256_matriz_anterior": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fontes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw},
        "formula": "100 * (saldo verificado - saldo programado) / abs(saldo programado)",
        "programacao_zero": "Desvio em MW preservado; percentual ausente",
        "programacao_incompleta": "Programação e desvios ausentes",
    }
    revised.to_csv(path, index=False)
    metadata["sha256_matriz_atual"] = hashlib.sha256(path.read_bytes()).hexdigest()
    output = ROOT / "dados_locais/experimentos/intercambio"
    output.mkdir(parents=True, exist_ok=True)
    (output / "atualizacao.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(revised.groupby(revised.din_instante.dt.year)[columns].count().to_string())
    print(f"Backup: {backup}. Demais colunas da matriz preservadas.")


if __name__ == "__main__":
    main()
