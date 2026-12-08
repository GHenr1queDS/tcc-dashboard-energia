import numpy as np
import pandas as pd
import pytest

from tcc_energia.cluster_radar import centroid_radar_profile


def inputs():
    data = pd.DataFrame(
        {
            "id_subsistema": ["SE"] * 5,
            "cluster_id": [0, 0, 0, 1, 1],
            "carga": [0, 25, 50, 75, 100],
            "rampa": [-10, -5, 0, 5, 10],
            "constante": [7] * 5,
        }
    )
    centers = pd.DataFrame(
        {
            "id_subsistema": ["SE", "SE"],
            "cluster_id": [0, 1],
            "carga": [25, 75],
            "rampa": [-5, 5],
            "constante": [7, 7],
        }
    )
    return data, centers


def test_radar_uses_historical_bounds_and_preserves_inputs():
    data, centers = inputs()
    original_data, original_centers = data.copy(deep=True), centers.copy(deep=True)
    result = centroid_radar_profile(data, centers, ["carga", "rampa", "constante"])
    assert result.escala_0_100.between(0, 100).all()
    charge = result.loc[result.variavel.eq("carga")]
    np.testing.assert_allclose(charge.escala_0_100, [100 * 24 / 98, 100 * 74 / 98])
    assert result.loc[result.variavel.eq("constante"), "escala_0_100"].eq(50).all()
    assert result.loc[result.variavel.eq("rampa"), "valor_original"].tolist() == [-5, 5]
    pd.testing.assert_frame_equal(data, original_data)
    pd.testing.assert_frame_equal(centers, original_centers)


def test_radar_only_uses_selected_features():
    data, centers = inputs()
    data["extra"] = 99
    centers["extra"] = 100
    result = centroid_radar_profile(data, centers, ["carga", "rampa", "constante"])
    assert "extra" not in set(result.variavel)


def test_radar_rejects_mixed_subsystems():
    data, centers = inputs()
    data.loc[0, "id_subsistema"] = "N"
    with pytest.raises(ValueError, match="subsistema por vez"):
        centroid_radar_profile(data, centers, ["carga", "rampa", "constante"])
