from __future__ import annotations

import numpy as np
import pandas as pd


def centroid_radar_profile(
    data: pd.DataFrame, centroids: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    if len(features) < 3 or len(set(features)) != len(features):
        raise ValueError("O gráfico estrela exige pelo menos três variáveis distintas.")
    required = {*features, "cluster_id", "id_subsistema"}
    if missing := required - set(data.columns):
        raise ValueError(f"Colunas ausentes no histórico: {sorted(missing)}")
    if missing := required - set(centroids.columns):
        raise ValueError(f"Colunas ausentes nos centroides: {sorted(missing)}")
    if data["id_subsistema"].dropna().nunique() != 1:
        raise ValueError("Selecione um subsistema por vez.")
    usable = data.dropna(subset=[*features, "cluster_id"])
    if usable.empty or not np.isfinite(usable[features].to_numpy(dtype=float)).all():
        raise ValueError("Histórico válido insuficiente para construir a escala.")
    subsystem = usable["id_subsistema"].iloc[0]
    centers = centroids.loc[centroids["id_subsistema"].eq(subsystem)].sort_values("cluster_id")
    if centers["cluster_id"].duplicated().any() or set(centers["cluster_id"]) != set(
        usable["cluster_id"]
    ):
        raise ValueError("Centroides incompatíveis com os grupos do histórico.")
    if not np.isfinite(centers[features].to_numpy(dtype=float)).all():
        raise ValueError("Os centroides contêm valores não finitos.")
    bounds = usable[features].quantile([0.01, 0.99])
    rows = []
    for _, center in centers.iterrows():
        for feature in features:
            low, high = bounds.loc[0.01, feature], bounds.loc[0.99, feature]
            value = float(center[feature])
            normalized = (
                50.0 if high == low else 100 * (np.clip(value, low, high) - low) / (high - low)
            )
            rows.append(
                {
                    "id_subsistema": subsystem,
                    "cluster_id": int(center["cluster_id"]),
                    "variavel": feature,
                    "valor_original": value,
                    "escala_0_100": float(normalized),
                    "limite_p1": float(low),
                    "limite_p99": float(high),
                }
            )
    return pd.DataFrame(rows)
