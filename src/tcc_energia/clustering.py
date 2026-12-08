from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler

BASE_FEATURES = ("fator_carga_observado", "val_cmo", "rampa_carga_pct_h")


@dataclass
class ClusterArtifacts:
    clustered_data: pd.DataFrame
    validation: pd.DataFrame
    centroids: pd.DataFrame


def add_electrical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    frame["din_instante"] = pd.to_datetime(frame["din_instante"], errors="coerce")
    frame = frame.sort_values(["id_subsistema", "din_instante"])
    group = frame.groupby("id_subsistema", group_keys=False)
    load = pd.to_numeric(frame["val_cargaenergiahomwmed"], errors="coerce")
    observed_peak = group["val_cargaenergiahomwmed"].transform("max").replace(0, np.nan)
    frame["fator_carga_observado"] = load / observed_peak
    frame["rampa_carga_mw_h"] = group["val_cargaenergiahomwmed"].diff()
    elapsed = group["din_instante"].diff()
    frame.loc[elapsed != timedelta(hours=1), "rampa_carga_mw_h"] = np.nan
    previous = group["val_cargaenergiahomwmed"].shift(1).replace(0, np.nan)
    frame["rampa_carga_pct_h"] = 100 * frame["rampa_carga_mw_h"] / previous
    for source, target in (
        ("rampa_carga_pct_h", "escore_anomalia_rampa"),
        ("val_cmo", "escore_anomalia_cmo"),
    ):
        median = group[source].transform("median")
        absolute_deviation = (frame[source] - median).abs()
        mad = (
            absolute_deviation.groupby(frame["id_subsistema"])
            .transform("median")
            .replace(0, np.nan)
        )
        frame[target] = 0.6745 * (frame[source] - median) / mad
    frame["anomalia_operacional"] = frame["escore_anomalia_rampa"].abs().ge(3.5) | frame[
        "escore_anomalia_cmo"
    ].abs().ge(3.5)

    generation_columns = [
        c for c in ("Eólica", "Hidroelétrica", "Nuclear", "Solar", "Térmica") if c in frame
    ]
    if generation_columns:
        available = frame[generation_columns].notna().any(axis=1)
        frame["geracao_disponivel"] = available
        frame["geracao_total_mw"] = frame[generation_columns].sum(axis=1, min_count=1)
        renewable = [c for c in ("Eólica", "Hidroelétrica", "Solar") if c in frame]
        frame["geracao_renovavel_mw"] = frame[renewable].sum(axis=1, min_count=1)
        denominator = frame["geracao_total_mw"].replace(0, np.nan)
        frame["participacao_renovavel_pct"] = 100 * frame["geracao_renovavel_mw"] / denominator
        if "Térmica" in frame:
            frame["participacao_termica_pct"] = 100 * frame["Térmica"] / denominator
        # Indicador parcial mantido para comparação com versões anteriores.
        frame["balanco_geracao_carga_proxy_mw"] = frame["geracao_total_mw"] - load
        if "saldo_intercambio_mw" in frame:
            frame["balanco_geracao_intercambio_carga_mw"] = (
                frame["geracao_total_mw"] + frame["saldo_intercambio_mw"] - load
            )
    else:
        frame["geracao_disponivel"] = False
    return frame


def _cluster_features(frame: pd.DataFrame) -> list[str]:
    features = [c for c in BASE_FEATURES if c in frame]
    if (
        "participacao_termica_pct" in frame
        and frame["participacao_termica_pct"].notna().mean() >= 0.7
    ):
        features.append("participacao_termica_pct")
    return features


def _stability_score(values: np.ndarray, k: int, reference: np.ndarray) -> float:
    rng = np.random.default_rng(42)
    scores: list[float] = []
    for seed in range(5):
        sample = rng.choice(len(values), size=max(k * 10, int(len(values) * 0.8)), replace=False)
        model = KMeans(n_clusters=k, n_init=20, random_state=100 + seed).fit(values[sample])
        scores.append(adjusted_rand_score(reference, model.predict(values)))
    return float(np.mean(scores))


def prepare_cluster_inputs(
    data: pd.DataFrame, features: list[str]
) -> tuple[np.ndarray, RobustScaler]:
    """Prepara a mesma geometria para o ajuste e sua visualização posterior."""
    # Evita que poucos outliers criem artificialmente clusters minúsculos.
    winsorized = data[features].copy()
    for column in features:
        lower, upper = winsorized[column].quantile([0.01, 0.99])
        winsorized[column] = winsorized[column].clip(lower, upper)
    scaler = RobustScaler()
    values = scaler.fit_transform(winsorized)
    return values, scaler


def _fit_region(
    region: pd.DataFrame, k_values: range
) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    features = _cluster_features(region)
    usable = region.dropna(subset=features).copy()
    if len(usable) < 100:
        raise ValueError("Menos de 100 observações completas para clusterização.")
    values, scaler = prepare_cluster_inputs(usable, features)
    candidates: list[tuple[float, int, KMeans, dict]] = []
    validation: list[dict] = []
    for k in k_values:
        if len(values) <= k:
            continue
        model = KMeans(n_clusters=k, n_init=30, random_state=42).fit(values)
        labels = model.labels_
        shares = pd.Series(labels).value_counts(normalize=True)
        row = {
            "k": k,
            "silhouette": float(
                silhouette_score(
                    values, labels, sample_size=min(2000, len(values)), random_state=42
                )
            ),
            "davies_bouldin": float(davies_bouldin_score(values, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(values, labels)),
            "menor_cluster_pct": float(shares.min() * 100),
            "estabilidade_ari": _stability_score(values, k, labels),
        }
        validation.append(row)
        if shares.min() >= 0.05:
            candidates.append((row["silhouette"], k, model, row))
    if not candidates:
        raise ValueError("Nenhum valor de k produziu clusters com participação mínima de 5%.")
    _, selected_k, selected, _ = max(candidates, key=lambda item: item[0])
    usable["cluster_id"] = selected.labels_

    raw_centroids = pd.DataFrame(
        scaler.inverse_transform(selected.cluster_centers_), columns=features
    )
    raw_centroids["cluster_id"] = range(selected_k)
    normalized_load = raw_centroids.get("fator_carga_observado", 0)
    normalized_cmo = raw_centroids.get("val_cmo", 0) / max(
        float(raw_centroids.get("val_cmo", pd.Series([1])).max()), 1
    )
    ramp = raw_centroids.get("rampa_carga_pct_h", 0).abs() / max(
        float(raw_centroids.get("rampa_carga_pct_h", pd.Series([1])).abs().max()), 1
    )
    raw_centroids["indice_regime"] = normalized_load + normalized_cmo + 0.25 * ramp
    order = raw_centroids.sort_values("indice_regime")["cluster_id"].tolist()
    labels = {}
    for position, cluster_id in enumerate(order):
        if position == 0:
            labels[cluster_id] = "Baixa solicitação"
        elif position == len(order) - 1:
            labels[cluster_id] = "Elevada solicitação/custo"
        else:
            labels[cluster_id] = f"Regime intermediário {position}"
    usable["regime_operacional"] = usable["cluster_id"].map(labels)
    raw_centroids["regime_operacional"] = raw_centroids["cluster_id"].map(labels)
    for row in validation:
        row["k_selecionado"] = selected_k
        row["variaveis"] = ", ".join(features)
    return usable, validation, raw_centroids


def cluster_by_subsystem(data: pd.DataFrame, k_min: int = 2, k_max: int = 6) -> ClusterArtifacts:
    enriched = add_electrical_indicators(data)
    clustered_parts: list[pd.DataFrame] = []
    validation_rows: list[dict] = []
    centroid_parts: list[pd.DataFrame] = []
    for subsystem, region in enriched.groupby("id_subsistema"):
        clustered, validation, centroids = _fit_region(region, range(k_min, k_max + 1))
        for row in validation:
            row["id_subsistema"] = subsystem
            row["escopo"] = "regional"
        centroids["id_subsistema"] = subsystem
        clustered_parts.append(clustered)
        validation_rows.extend(validation)
        centroid_parts.append(centroids)

    # Referência nacional para testar a hipótese de que o treinamento regional
    # separa melhor regimes com escalas elétricas distintas.
    _, global_validation, global_centroids = _fit_region(enriched, range(k_min, k_max + 1))
    for row in global_validation:
        row["id_subsistema"] = "GLOBAL"
        row["escopo"] = "global"
    global_centroids["id_subsistema"] = "GLOBAL"
    validation_rows.extend(global_validation)
    centroid_parts.append(global_centroids)
    clustered_keys = pd.concat(clustered_parts).set_index(["id_subsistema", "din_instante"])
    base = enriched.set_index(["id_subsistema", "din_instante"])
    for column in ("cluster_id", "regime_operacional"):
        base[column] = clustered_keys[column]
    return ClusterArtifacts(
        clustered_data=base.reset_index(),
        validation=pd.DataFrame(validation_rows),
        centroids=pd.concat(centroid_parts, ignore_index=True),
    )
