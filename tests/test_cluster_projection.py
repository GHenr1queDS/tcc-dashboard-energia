import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.preprocessing import RobustScaler

from tcc_energia.cluster_projection import project_regimes_pca
from tcc_energia.clustering import prepare_cluster_inputs
from tcc_energia.dashboard_utils import cluster_display_labels


def example():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 4))
    x[:50, 0] -= 2
    x[50:, 0] += 2
    features = ["carga", "cmo", "rampa", "termica"]
    data = pd.DataFrame(x, columns=features)
    data["cluster_id"] = np.repeat([0, 1], 50)
    data["id_subsistema"] = "SE"
    data["din_instante"] = pd.date_range("2026-01-01", periods=100, freq="h")
    clipped = data[features].clip(data[features].quantile(.01), data[features].quantile(.99), axis=1)
    centers = clipped.groupby(data["cluster_id"]).mean().reset_index()
    centers["id_subsistema"] = "SE"
    return data, centers, features


def test_preprocessing_matches_original_training_operations():
    data, _, features = example()
    original = data[features].copy()
    for column in features:
        lower, upper = original[column].quantile([.01, .99])
        original[column] = original[column].clip(lower, upper)
    expected = RobustScaler().fit_transform(original)
    actual, _ = prepare_cluster_inputs(data, features)
    np.testing.assert_array_equal(actual, expected)


def test_pca_preserves_labels_inputs_and_projects_saved_centers():
    data, centers, features = example()
    before, centers_before = data.copy(deep=True), centers.copy(deep=True)
    result = project_regimes_pca(data, centers, features)
    assert_frame_equal(data, before)
    assert_frame_equal(centers, centers_before)
    np.testing.assert_array_equal(result.points.cluster_id, data.cluster_id)
    assert 0 < sum(result.explained_variance_ratio) <= 1
    assert result.components.shape == (4, 2)
    # Uma transformação afim projeta a média na média das projeções.
    np.testing.assert_allclose(
        result.centroids[["cp1", "cp2"]],
        result.points.groupby("cluster_id")[["cp1", "cp2"]].mean(), atol=1e-12,
    )


def test_projection_works_with_nonconsecutive_indices():
    data, centers, features = example()
    data.index = np.arange(100) * 3
    result = project_regimes_pca(data, centers, features)
    np.testing.assert_array_equal(result.points.index, data.index)
    np.testing.assert_array_equal(result.points.din_instante, data.din_instante)
    assert result.points[["cp1", "cp2"]].notna().all().all()


def test_missing_features_are_excluded_without_losing_date_alignment():
    data, centers, features = example()
    data.loc[2, "cmo"] = np.nan
    result = project_regimes_pca(data, centers, features)
    assert len(result.points) == 99
    assert 2 not in result.points.index
    assert result.points.loc[3, "din_instante"] == data.loc[3, "din_instante"]


def test_pca_rejects_multiple_regions_and_constant_input():
    data, centers, features = example()
    data.loc[0, "id_subsistema"] = "N"
    with pytest.raises(ValueError, match="subsistema por vez"):
        project_regimes_pca(data, centers, features)
    data["id_subsistema"] = "SE"
    data[features] = 1.0
    with pytest.raises(ValueError, match="constantes"):
        project_regimes_pca(data, centers, features)


def test_neutral_labels_preserve_missing_values():
    result = cluster_display_labels(pd.Series([0, 1, np.nan]))
    assert result.iloc[:2].tolist() == ["Grupo 0", "Grupo 1"]
    assert pd.isna(result.iloc[2])


def test_projection_never_refits_kmeans(monkeypatch):
    from sklearn.cluster import KMeans
    def forbidden(*args, **kwargs):
        raise AssertionError("A projeção não deve refazer o K-Means.")
    monkeypatch.setattr(KMeans, "fit", forbidden)
    data, centers, features = example()
    assert len(project_regimes_pca(data, centers, features).points) == len(data)


def test_projection_rejects_incompatible_saved_centers():
    data, centers, features = example()
    with pytest.raises(ValueError, match="incompatíveis"):
        project_regimes_pca(data, centers.iloc[:1], features)
