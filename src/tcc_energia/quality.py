from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class QualityReport:
    dataset: str
    generated_at_utc: str
    rows: int
    columns: int
    start: str | None
    end: str | None
    duplicate_rows: int
    duplicate_keys: int
    missing_by_column: dict[str, int]
    missing_percent_by_column: dict[str, float]
    negative_by_column: dict[str, int]
    invalid_timestamps: int
    gaps_by_subsystem: dict[str, int]
    expected_frequency_minutes: int | None
    freshness_hours: float | None
    quality_score: float
    warnings: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _iso(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).isoformat()


def _frequency_gaps(
    data: pd.DataFrame,
    timestamp_col: str,
    subsystem_col: str,
    expected_minutes: int,
) -> dict[str, int]:
    result: dict[str, int] = {}
    if subsystem_col not in data or timestamp_col not in data:
        return result
    expected = timedelta(minutes=expected_minutes)
    for subsystem, group in data.dropna(subset=[timestamp_col]).groupby(subsystem_col):
        timestamps = pd.Series(group[timestamp_col].drop_duplicates().sort_values())
        if len(timestamps) < 2:
            result[str(subsystem)] = 0
            continue
        deltas = timestamps.diff().dropna()
        result[str(subsystem)] = int(np.maximum(np.ceil(deltas / expected) - 1, 0).sum())
    return result


def audit_dataframe(
    data: pd.DataFrame,
    dataset: str,
    *,
    timestamp_col: str = "din_instante",
    subsystem_col: str = "id_subsistema",
    key_columns: Iterable[str] | None = None,
    numeric_nonnegative: Iterable[str] = (),
    expected_frequency_minutes: int | None = None,
    now: pd.Timestamp | None = None,
) -> QualityReport:
    """Gera um laudo objetivo sem alterar silenciosamente os dados."""
    frame = data.copy()
    invalid_timestamps = 0
    start = end = None
    freshness_hours = None
    if timestamp_col in frame:
        original_present = frame[timestamp_col].notna()
        frame[timestamp_col] = pd.to_datetime(frame[timestamp_col], errors="coerce", utc=True)
        invalid_timestamps = int((original_present & frame[timestamp_col].isna()).sum())
        valid = frame[timestamp_col].dropna()
        if not valid.empty:
            start, end = valid.min(), valid.max()
            reference = now if now is not None else pd.Timestamp.now(tz="UTC")
            reference = pd.Timestamp(reference)
            reference = reference.tz_localize("UTC") if reference.tzinfo is None else reference.tz_convert("UTC")
            freshness_hours = max(0.0, (reference - end).total_seconds() / 3600)

    keys = list(key_columns or [c for c in (subsystem_col, timestamp_col) if c in frame])
    duplicate_keys = int(frame.duplicated(keys).sum()) if keys else 0
    missing = {c: int(frame[c].isna().sum()) for c in frame.columns}
    denominator = max(len(frame), 1)
    missing_pct = {c: round(value * 100 / denominator, 3) for c, value in missing.items()}
    negative: dict[str, int] = {}
    for column in numeric_nonnegative:
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            negative[column] = int((values < 0).sum())

    gaps = (
        _frequency_gaps(frame, timestamp_col, subsystem_col, expected_frequency_minutes)
        if expected_frequency_minutes
        else {}
    )
    warnings: list[str] = []
    missing_total = sum(missing.values())
    if missing_total:
        warnings.append(f"{missing_total} valores ausentes; ausência não foi convertida em zero.")
    if duplicate_keys:
        warnings.append(f"{duplicate_keys} chaves temporais duplicadas.")
    if invalid_timestamps:
        warnings.append(f"{invalid_timestamps} timestamps inválidos.")
    if sum(negative.values()):
        warnings.append("Há grandezas que deveriam ser não negativas com valor negativo.")
    if sum(gaps.values()):
        warnings.append(f"Foram estimadas {sum(gaps.values())} lacunas na série temporal.")

    penalties = (
        min(35.0, missing_total * 100 / max(frame.size, 1))
        + min(20.0, duplicate_keys * 100 / denominator)
        + min(20.0, invalid_timestamps * 100 / denominator)
        + min(15.0, sum(negative.values()) * 100 / denominator)
        + min(10.0, sum(gaps.values()) * 100 / denominator)
    )
    score = round(max(0.0, 100.0 - penalties), 2)
    return QualityReport(
        dataset=dataset,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        rows=len(frame),
        columns=len(frame.columns),
        start=_iso(start),
        end=_iso(end),
        duplicate_rows=int(frame.duplicated().sum()),
        duplicate_keys=duplicate_keys,
        missing_by_column=missing,
        missing_percent_by_column=missing_pct,
        negative_by_column=negative,
        invalid_timestamps=invalid_timestamps,
        gaps_by_subsystem=gaps,
        expected_frequency_minutes=expected_frequency_minutes,
        freshness_hours=round(freshness_hours, 2) if freshness_hours is not None else None,
        quality_score=score,
        warnings=warnings,
    )


def validate_required_columns(data: pd.DataFrame, required: Iterable[str], dataset: str) -> None:
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"{dataset}: colunas obrigatórias ausentes: {', '.join(missing)}")
