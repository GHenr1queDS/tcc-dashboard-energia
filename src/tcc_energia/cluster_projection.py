"""Projeção PCA dos grupos existentes, sem refazer a clusterização."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .clustering import prepare_cluster_inputs


@dataclass
class ClusterProjection:
    points: pd.DataFrame
    centroids: pd.DataFrame
    components: pd.DataFrame
    explained_variance_ratio: tuple[float, float]
    features: tuple[str, ...]


def project_regimes_pca(
    data: pd.DataFrame, centroids: pd.DataFrame, features: list[str]
) -> ClusterProjection:
    """Ajusta PCA no histórico completo de UM subsistema, mantendo seus rótulos.

    O chamador filtra o período e amostra os pontos somente após esta função.
    As entradas são as variáveis registradas no artefato de validação original.
    Centroides devem estar nas unidades de entrada, com extremos já limitados.
    """
    if len(features) < 2 or len(set(features)) != len(features):
        raise ValueError("A projeção exige pelo menos duas variáveis distintas.")
    required = {*features, "cluster_id", "id_subsistema", "din_instante"}
    if missing := required - set(data.columns):
        raise ValueError(f"Colunas ausentes para PCA: {sorted(missing)}")
    if data["id_subsistema"].dropna().nunique() != 1:
        raise ValueError("Ajuste o PCA de um subsistema por vez.")
    usable = data.dropna(subset=[*features, "cluster_id"]).copy()
    if len(usable) < 3:
        raise ValueError("Menos de três observações completas para PCA.")
    if not np.isfinite(usable[features].to_numpy(dtype=float)).all():
        raise ValueError("As entradas do PCA contêm valores não finitos.")
    if not np.equal(usable["cluster_id"], np.floor(usable["cluster_id"])).all():
        raise ValueError("Identificadores de grupo devem ser inteiros.")
    if missing := {*features, "cluster_id", "id_subsistema"} - set(centroids.columns):
        raise ValueError(f"Colunas ausentes nos centroides: {sorted(missing)}")
    subsystem = str(usable["id_subsistema"].iloc[0])
    centers = centroids[centroids["id_subsistema"].astype(str) == subsystem].copy()
    if centers["cluster_id"].duplicated().any() or set(centers["cluster_id"]) != set(
        usable["cluster_id"]
    ):
        raise ValueError("Centroides incompatíveis com os grupos do subsistema.")
    if not np.isfinite(centers[features].to_numpy(dtype=float)).all():
        raise ValueError("Os centroides contêm valores não finitos.")

    values, scaler = prepare_cluster_inputs(usable, features)
    if np.var(values, axis=0).sum() <= 0:
        raise ValueError("As variáveis são constantes; PCA sem variância para representar.")
    pca = PCA(n_components=2, svd_solver="full", whiten=False)
    scores = pca.fit_transform(values)
    center_scores = pca.transform(scaler.transform(centers[features]))
    for frame, coordinates in ((usable, scores), (centers, center_scores)):
        frame["cp1"], frame["cp2"] = coordinates[:, 0], coordinates[:, 1]
        frame["grupo"] = frame["cluster_id"].map(lambda value: f"Grupo {int(value)}")
    components = pd.DataFrame(pca.components_.T, index=features, columns=["cp1", "cp2"])
    components.index.name = "variavel"
    return ClusterProjection(
        points=usable,
        centroids=centers.sort_values("cluster_id"),
        components=components,
        explained_variance_ratio=tuple(float(v) for v in pca.explained_variance_ratio_),
        features=tuple(features),
    )
