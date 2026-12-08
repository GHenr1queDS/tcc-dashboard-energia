from __future__ import annotations

import pandas as pd

QUALITY_DATASET_LABELS = {
    "matriz_macro": "Matriz diária",
    "matriz_micro": "Matriz horária",
}

QUALITY_COLUMN_LABELS = {
    "id_subsistema": "Subsistema",
    "nom_subsistema": "Nome do subsistema",
    "din_instante": "Data e hora",
    "val_cargaenergiamwmed": "Carga diária",
    "val_cargaenergiahomwmed": "Carga horária",
    "val_cmomediasemanal": "CMO semanal",
    "val_cmo": "CMO",
    "Eólica": "Geração eólica",
    "Hidroelétrica": "Geração hidrelétrica",
    "Nuclear": "Geração nuclear",
    "Solar": "Geração solar",
    "Térmica": "Geração térmica",
    "importacao_mw": "Importação",
    "exportacao_mw": "Exportação",
    "saldo_intercambio_mw": "Saldo de intercâmbio",
}


def quality_dataset_label(value: object) -> str:
    """Converte identificadores internos das matrizes em rótulos de apresentação."""
    text = str(value) if value is not None else "Base"
    return QUALITY_DATASET_LABELS.get(text, text.replace("_", " ").strip().capitalize())


def quality_column_label(value: object) -> str:
    """Converte nomes internos de colunas em grandezas legíveis no painel."""
    text = str(value)
    return QUALITY_COLUMN_LABELS.get(text, text.replace("_", " ").strip().capitalize())


def format_quality_datetime(value: object, *, include_time: bool = True) -> str:
    """Formata datas ISO dos relatórios de qualidade no padrão brasileiro."""
    timestamp = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(timestamp):
        return "N/D"
    pattern = "%d/%m/%Y %H:%M" if include_time else "%d/%m/%Y"
    return timestamp.strftime(pattern)


def humanize_quality_text(value: object) -> str:
    """Substitui identificadores técnicos em avisos destinados ao usuário."""
    text = str(value)
    replacements = {**QUALITY_DATASET_LABELS, **QUALITY_COLUMN_LABELS}
    for source in sorted(replacements, key=len, reverse=True):
        text = text.replace(source, replacements[source])
    return text


def summarize_nuclear_by_semester(data: pd.DataFrame) -> pd.DataFrame:
    """Resume a geração nuclear horária e identifica semestres incompletos."""
    required = {"din_instante", "Nuclear"}
    if not required.issubset(data.columns):
        return pd.DataFrame()
    valid = data.dropna(subset=["din_instante", "Nuclear"]).copy()
    if valid.empty:
        return pd.DataFrame()
    valid["din_instante"] = pd.to_datetime(valid["din_instante"], errors="coerce")
    valid = valid.dropna(subset=["din_instante"])
    if valid.empty:
        return pd.DataFrame()
    valid["ano"] = valid["din_instante"].dt.year
    valid["numero_semestre"] = valid["din_instante"].dt.month.le(6).map({True: 1, False: 2})
    valid["energia_nuclear_mwh"] = valid["Nuclear"]
    if "geracao_total_mw" in valid:
        valid["participacao_nuclear_pct"] = 100 * valid["Nuclear"] / valid["geracao_total_mw"]
    else:
        valid["participacao_nuclear_pct"] = pd.NA

    summary = valid.groupby(["ano", "numero_semestre"], as_index=False).agg(
        inicio=("din_instante", "min"),
        fim=("din_instante", "max"),
        horas_validas=("Nuclear", "count"),
        potencia_media_mw=("Nuclear", "mean"),
        energia_gwh=("energia_nuclear_mwh", lambda values: values.sum() / 1000),
        participacao_media_pct=("participacao_nuclear_pct", "mean"),
    )

    def expected_bounds(row: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
        start_month = 1 if row["numero_semestre"] == 1 else 7
        end_month = 6 if row["numero_semestre"] == 1 else 12
        start = pd.Timestamp(year=int(row["ano"]), month=start_month, day=1)
        end = pd.Timestamp(year=int(row["ano"]), month=end_month, day=1) + pd.offsets.MonthEnd(0)
        return start, end + pd.Timedelta(23, unit="h")

    bounds = summary.apply(expected_bounds, axis=1)
    summary["periodo_completo"] = [
        row.inicio <= start and row.fim >= end
        for row, (start, end) in zip(summary.itertuples(), bounds)
    ]
    summary["periodo"] = summary.apply(
        lambda row: f"{int(row['ano'])}-S{int(row['numero_semestre'])}"
        + ("" if row["periodo_completo"] else " (parcial)"),
        axis=1,
    )
    summary["situação"] = summary["periodo_completo"].map(
        {True: "Semestre completo", False: "Período parcial"}
    )
    return summary


def sample_valid_regimes(data: pd.DataFrame, max_rows: int = 3000) -> pd.DataFrame:
    """Remove regimes ausentes e limita a amostra sem exceder a população."""
    if "regime_operacional" not in data:
        return data.copy()
    valid = data.dropna(subset=["regime_operacional"]).copy()
    if len(valid) <= max_rows:
        return valid
    return valid.sample(n=max_rows, random_state=42)


def cluster_display_labels(values: pd.Series) -> pd.Series:
    """Identifica os grupos sem atribuir uma ordem de solicitação ou custo."""
    numbers = pd.to_numeric(values, errors="coerce")
    return numbers.map(lambda value: f"Grupo {int(value)}" if pd.notna(value) else pd.NA).astype(
        "string"
    )


def summarize_interchange_behavior(
    data: pd.DataFrame, dominance_threshold: float = 0.60
) -> pd.DataFrame:
    """Resume o sentido do intercâmbio sem confundir saldo médio com predominância temporal."""
    required = {"id_subsistema", "saldo_intercambio_mw"}
    if not required.issubset(data.columns):
        return pd.DataFrame()
    valid = data.dropna(subset=["id_subsistema", "saldo_intercambio_mw"]).copy()
    if valid.empty:
        return pd.DataFrame()
    valid["hora_importadora"] = valid["saldo_intercambio_mw"] > 0
    valid["hora_exportadora"] = valid["saldo_intercambio_mw"] < 0
    summary = (
        valid.groupby("id_subsistema")
        .agg(
            saldo_intercambio_medio_mw=("saldo_intercambio_mw", "mean"),
            saldo_intercambio_mediano_mw=("saldo_intercambio_mw", "median"),
            horas_analisadas=("saldo_intercambio_mw", "size"),
            fracao_horas_importadoras=("hora_importadora", "mean"),
            fracao_horas_exportadoras=("hora_exportadora", "mean"),
        )
        .reset_index()
    )
    summary["horas_importadoras_pct"] = 100 * summary["fracao_horas_importadoras"]
    summary["horas_exportadoras_pct"] = 100 * summary["fracao_horas_exportadoras"]

    def classify(row: pd.Series) -> str:
        if row["fracao_horas_importadoras"] >= dominance_threshold:
            return "Predominantemente importador"
        if row["fracao_horas_exportadoras"] >= dominance_threshold:
            return "Predominantemente exportador"
        return "Alternante"

    summary["comportamento"] = summary.apply(classify, axis=1)
    return summary.drop(columns=["fracao_horas_importadoras", "fracao_horas_exportadoras"])
