from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "dados_locais"
RAW_DIR = DATA_DIR / "brutos"
ARTIFACT_DIR = DATA_DIR / "artefatos"

SUBSYSTEM_NAMES = {
    "N": "NORTE",
    "NE": "NORDESTE",
    "S": "SUL",
    "SE": "SUDESTE/CENTRO-OESTE",
}

GENERATION_RENAMES = {
    "EOLIELÉTRICA": "Eólica",
    "EOLIELETRICA": "Eólica",
    "FOTOVOLTAICA": "Solar",
    "HIDROELÉTRICA": "Hidroelétrica",
    "HIDROELETRICA": "Hidroelétrica",
    "TÉRMICA": "Térmica",
    "TERMICA": "Térmica",
    "NUCLEAR": "Nuclear",
}

GENERATION_TYPES = ("Eólica", "Hidroelétrica", "Nuclear", "Solar", "Térmica")
RENEWABLE_TYPES = ("Eólica", "Hidroelétrica", "Solar")

DATASETS = {
    "carga_diaria": "carga-energia",
    "cmo_semanal": "cmo-semanal",
    "carga_horaria": "curva-carga",
    "cmo_semi_horario": "cmo-semi-horario",
    "geracao_usina": "geracao-usina-2",
    "intercambio": "intercambio-nacional",
}
