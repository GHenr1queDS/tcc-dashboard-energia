from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import DATASETS, GENERATION_RENAMES, GENERATION_TYPES, RAW_DIR
from .quality import audit_dataframe, validate_required_columns
from .interchange import add_interchange_deviation


class ONSClient:
    base_url = "https://dados.ons.org.br/api/3/action"

    def __init__(self, raw_dir: Path = RAW_DIR, timeout: int = 45):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        retry = Retry(
            total=4,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "UFES-TCC-ONS/0.2 (uso academico)"})
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def dataset_metadata(self, dataset_id: str) -> dict:
        response = self.session.get(
            f"{self.base_url}/package_show", params={"id": dataset_id}, timeout=self.timeout
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("success"):
            raise RuntimeError(f"A API do ONS não retornou sucesso para {dataset_id}.")
        return payload["result"]

    @staticmethod
    def _resource_year(resource: dict) -> int | None:
        text = " ".join(str(resource.get(key, "")) for key in ("name", "description", "url"))
        years = re.findall(r"(?<!\d)(20\d{2})(?!\d)", text)
        return int(years[-1]) if years else None

    def csv_resources(self, dataset_id: str, years: Iterable[int]) -> tuple[dict, list[dict]]:
        metadata = self.dataset_metadata(dataset_id)
        requested = set(years)
        resources = []
        for resource in metadata.get("resources", []):
            fmt = str(resource.get("format", "")).upper()
            if fmt != "CSV" and not str(resource.get("url", "")).lower().endswith(".csv"):
                continue
            year = self._resource_year(resource)
            if year in requested:
                resources.append({**resource, "detected_year": year})
        # O catálogo às vezes publica duas entradas para a mesma URL.
        resources = list({resource["url"]: resource for resource in resources}.values())
        found = {r["detected_year"] for r in resources}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"{dataset_id}: recursos CSV não encontrados para os anos {missing}.")
        resources.sort(key=lambda item: item["detected_year"])
        return metadata, resources

    def download(self, dataset_id: str, resource: dict, force: bool = False) -> Path:
        resource_name = re.sub(
            r"[^A-Za-z0-9_-]+", "_", str(resource.get("name") or resource["detected_year"])
        )
        url_suffix = hashlib.sha256(resource["url"].encode("utf-8")).hexdigest()[:8]
        destination = self.raw_dir / f"{dataset_id}_{resource_name}_{url_suffix}.csv"
        if destination.exists() and destination.stat().st_size > 0 and not force:
            return destination
        temporary = destination.with_suffix(".csv.part")
        response = self.session.get(resource["url"], timeout=self.timeout, stream=True)
        response.raise_for_status()
        with temporary.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
        temporary.replace(destination)
        return destination


def _read_ons_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            frame = pd.read_csv(path, sep=";", encoding=encoding, low_memory=False)
            if len(frame.columns) == 1:
                frame = pd.read_csv(path, sep=",", encoding=encoding, low_memory=False)
            frame.columns = frame.columns.str.strip()
            return frame
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            last_error = error
    raise ValueError(f"Não foi possível ler {path}: {last_error}")


def _to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip()
    if text.str.contains(",", regex=False).mean() > 0.5:
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")


def _normalize_common(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["din_instante"] = pd.to_datetime(
        data["din_instante"], errors="coerce", utc=True
    ).dt.tz_localize(None)
    if "id_subsistema" in data:
        data["id_subsistema"] = data["id_subsistema"].astype("string").str.strip().str.upper()
    if "nom_subsistema" in data:
        data["nom_subsistema"] = data["nom_subsistema"].astype("string").str.strip().str.upper()
    return data


def _concat_dataset(
    client: ONSClient, dataset_id: str, years: Iterable[int], force: bool
) -> tuple[pd.DataFrame, dict]:
    metadata, resources = client.csv_resources(dataset_id, years)
    frames, source_rows = [], []
    for resource in resources:
        path = client.download(dataset_id, resource, force=force)
        frames.append(_read_ons_csv(path))
        source_rows.append(
            {
                "year": resource["detected_year"],
                "url": resource["url"],
                "local_file": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            }
        )
    return pd.concat(frames, ignore_index=True), {
        "dataset_id": dataset_id,
        "title": metadata.get("title"),
        "metadata_modified": metadata.get("metadata_modified"),
        "resources": source_rows,
    }


def build_macro(carga: pd.DataFrame, cmo: pd.DataFrame) -> pd.DataFrame:
    load_columns = ["id_subsistema", "nom_subsistema", "din_instante", "val_cargaenergiamwmed"]
    cmo_columns = ["id_subsistema", "din_instante", "val_cmomediasemanal"]
    validate_required_columns(carga, load_columns, "carga diária")
    validate_required_columns(cmo, cmo_columns, "CMO semanal")
    carga, cmo = _normalize_common(carga), _normalize_common(cmo)
    carga["val_cargaenergiamwmed"] = _to_numeric(carga["val_cargaenergiamwmed"])
    cmo["val_cmomediasemanal"] = _to_numeric(cmo["val_cmomediasemanal"])
    carga = carga[load_columns].dropna(subset=["id_subsistema", "din_instante"])
    cmo = cmo[cmo_columns].dropna(subset=["id_subsistema", "din_instante"])
    result = pd.merge_asof(
        carga.sort_values(["din_instante", "id_subsistema"]),
        cmo.sort_values(["din_instante", "id_subsistema"]),
        on="din_instante",
        by="id_subsistema",
        direction="backward",
        tolerance=timedelta(days=7),
    )
    result["cmo_disponivel"] = result["val_cmomediasemanal"].notna()
    return result.sort_values(["id_subsistema", "din_instante"]).reset_index(drop=True)


def build_interchange(interchange: pd.DataFrame | None) -> pd.DataFrame:
    """Converte fluxos origem-destino em importação, exportação e saldo por subsistema."""
    columns = [
        "din_instante",
        "id_subsistema_origem",
        "id_subsistema_destino",
        "val_intercambiomwmed",
        "val_intercambioprogmwmed",
    ]
    output_columns = [
        "din_instante",
        "id_subsistema",
        "importacao_mw",
        "exportacao_mw",
        "saldo_intercambio_mw",
        "importacao_programada_mw",
        "exportacao_programada_mw",
        "saldo_intercambio_programado_mw",
        "desvio_intercambio_mw",
        "desvio_intercambio_pct",
        "intercambio_programado_disponivel",
    ]
    if interchange is None or interchange.empty:
        return pd.DataFrame(columns=output_columns)
    validate_required_columns(interchange, columns[:-1], "intercâmbio entre subsistemas")
    flows = interchange.reindex(columns=columns).copy()
    flows["din_instante"] = (
        pd.to_datetime(flows["din_instante"], errors="coerce", utc=True)
        .dt.tz_localize(None)
        .dt.floor("h")
    )
    for column in ("id_subsistema_origem", "id_subsistema_destino"):
        flows[column] = flows[column].astype("string").str.strip().str.upper()
    for column in ("val_intercambiomwmed", "val_intercambioprogmwmed"):
        flows[column] = _to_numeric(flows[column])
    flows = flows.dropna(subset=["din_instante", "id_subsistema_origem", "id_subsistema_destino"])

    def aggregate_direction(value_column: str, suffix: str = "") -> pd.DataFrame:
        values = flows[value_column]
        origin = pd.DataFrame(
            {
                "din_instante": flows["din_instante"],
                "id_subsistema": flows["id_subsistema_origem"],
                f"importacao{suffix}_mw": (-values).clip(lower=0),
                f"exportacao{suffix}_mw": values.clip(lower=0),
                "disponivel": values.notna(),
            }
        )
        destination = pd.DataFrame(
            {
                "din_instante": flows["din_instante"],
                "id_subsistema": flows["id_subsistema_destino"],
                f"importacao{suffix}_mw": values.clip(lower=0),
                f"exportacao{suffix}_mw": (-values).clip(lower=0),
                "disponivel": values.notna(),
            }
        )
        grouped = pd.concat([origin, destination], ignore_index=True).groupby(
            ["din_instante", "id_subsistema"]
        )
        totals = grouped[[f"importacao{suffix}_mw", f"exportacao{suffix}_mw"]].sum(min_count=1)
        totals.loc[~grouped["disponivel"].all(), :] = np.nan
        return totals.reset_index()

    verified = aggregate_direction("val_intercambiomwmed")
    programmed = aggregate_direction("val_intercambioprogmwmed", "_programada")
    result = verified.merge(programmed, on=["din_instante", "id_subsistema"], how="outer")
    result["saldo_intercambio_mw"] = result["importacao_mw"] - result["exportacao_mw"]
    result["saldo_intercambio_programado_mw"] = (
        result["importacao_programada_mw"] - result["exportacao_programada_mw"]
    )
    result = add_interchange_deviation(result)
    return (
        result[output_columns].sort_values(["id_subsistema", "din_instante"]).reset_index(drop=True)
    )


def build_micro(
    carga: pd.DataFrame,
    cmo: pd.DataFrame,
    geracao: pd.DataFrame | None,
    intercambio: pd.DataFrame | None = None,
) -> pd.DataFrame:
    load_columns = ["id_subsistema", "nom_subsistema", "din_instante", "val_cargaenergiahomwmed"]
    cmo_columns = ["id_subsistema", "din_instante", "val_cmo"]
    validate_required_columns(carga, load_columns, "curva de carga")
    validate_required_columns(cmo, cmo_columns, "CMO semi-horário")
    carga, cmo = _normalize_common(carga), _normalize_common(cmo)
    carga["val_cargaenergiahomwmed"] = _to_numeric(carga["val_cargaenergiahomwmed"])
    cmo["val_cmo"] = _to_numeric(cmo["val_cmo"])
    carga = carga[load_columns].dropna(subset=["id_subsistema", "din_instante"])
    cmo = cmo[cmo_columns].dropna(subset=["id_subsistema", "din_instante"])
    result = pd.merge_asof(
        carga.sort_values(["din_instante", "id_subsistema"]),
        cmo.sort_values(["din_instante", "id_subsistema"]),
        on="din_instante",
        by="id_subsistema",
        direction="backward",
        tolerance=timedelta(minutes=60),
    )
    result["cmo_disponivel"] = result["val_cmo"].notna()
    if geracao is not None and not geracao.empty:
        required = ["din_instante", "id_subsistema", "nom_tipousina", "val_geracao"]
        validate_required_columns(geracao, required, "geração por usina")
        generation = _normalize_common(geracao)
        generation["val_geracao"] = _to_numeric(generation["val_geracao"])
        generation["nom_tipousina"] = (
            generation["nom_tipousina"]
            .astype("string")
            .str.strip()
            .str.upper()
            .replace(GENERATION_RENAMES)
        )
        generation["din_instante"] = generation["din_instante"].dt.floor("h")
        generation = generation.drop_duplicates()
        grouped = (
            generation.groupby(["din_instante", "id_subsistema", "nom_tipousina"], dropna=False)[
                "val_geracao"
            ]
            .sum(min_count=1)
            .reset_index()
        )
        pivot = grouped.pivot_table(
            index=["din_instante", "id_subsistema"],
            columns="nom_tipousina",
            values="val_geracao",
            aggfunc="sum",
        ).reset_index()
        for column in GENERATION_TYPES:
            if column not in pivot:
                pivot[column] = np.nan
        result = result.merge(
            pivot[["din_instante", "id_subsistema", *GENERATION_TYPES]],
            on=["din_instante", "id_subsistema"],
            how="left",
            validate="one_to_one",
        )
        result["geracao_disponivel"] = result[list(GENERATION_TYPES)].notna().any(axis=1)
    else:
        for column in GENERATION_TYPES:
            result[column] = np.nan
        result["geracao_disponivel"] = False
    interchange_by_subsystem = build_interchange(intercambio)
    if not interchange_by_subsystem.empty:
        result = result.merge(
            interchange_by_subsystem,
            on=["din_instante", "id_subsistema"],
            how="left",
            validate="one_to_one",
        )
    else:
        for column in (
            "importacao_mw",
            "exportacao_mw",
            "saldo_intercambio_mw",
            "importacao_programada_mw",
            "exportacao_programada_mw",
            "saldo_intercambio_programado_mw",
            "desvio_intercambio_mw",
            "desvio_intercambio_pct",
        ):
            result[column] = np.nan
    result["intercambio_disponivel"] = result["saldo_intercambio_mw"].notna()
    result["intercambio_programado_disponivel"] = result["saldo_intercambio_programado_mw"].notna()
    return result.sort_values(["id_subsistema", "din_instante"]).reset_index(drop=True)


def collect_and_build(
    start_year: int, end_year: int, *, force: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    years = range(start_year, end_year + 1)
    client, sources, frames = ONSClient(), {}, {}
    for logical_name, dataset_id in DATASETS.items():
        frames[logical_name], sources[logical_name] = _concat_dataset(
            client, dataset_id, years, force
        )
        time.sleep(0.1)
    macro = build_macro(frames["carga_diaria"], frames["cmo_semanal"])
    micro = build_micro(
        frames["carga_horaria"],
        frames["cmo_semi_horario"],
        frames["geracao_usina"],
        frames["intercambio"],
    )
    quality = {
        "macro": audit_dataframe(
            macro,
            "matriz_macro",
            assessed_columns=(
                "id_subsistema",
                "din_instante",
                "val_cargaenergiamwmed",
                "val_cmomediasemanal",
            ),
            numeric_nonnegative=("val_cargaenergiamwmed",),
            numeric_negative_informational=("val_cmomediasemanal",),
            expected_frequency_minutes=1440,
        ).to_dict(),
        "micro": audit_dataframe(
            micro,
            "matriz_micro",
            assessed_columns=(
                "id_subsistema",
                "din_instante",
                "val_cargaenergiahomwmed",
                "val_cmo",
                *GENERATION_TYPES,
                "importacao_mw",
                "exportacao_mw",
                "saldo_intercambio_mw",
            ),
            applicable_subsystems_by_column={"Nuclear": ("SE",)},
            numeric_nonnegative=("val_cargaenergiahomwmed", *GENERATION_TYPES),
            numeric_negative_informational=("val_cmo",),
            expected_frequency_minutes=60,
        ).to_dict(),
    }
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_period": {"start_year": start_year, "end_year": end_year},
        "sources": sources,
    }
    return macro, micro, quality, manifest


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
