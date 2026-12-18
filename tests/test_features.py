import pandas as pd
import pytest

from features import CITY_CENTRE, FEATURES, build_features, building_ids, distance_km


def sample_sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id_mutation": ["a", "b", "c"],
            "date_mutation": ["2024-01-05", "2024-02-06", "2024-03-07"],
            "valeur_fonciere": [100_000, 300_000, 450_000],
            "type_local": ["Appartement", "Maison", "Appartement"],
            "surface_reelle_bati": [25, 60, 110],
            "nombre_pieces_principales": [1, 3, 5],
            "has_outbuilding": [False, True, True],
            "land_m2": [450.0, 300.0, 450.0],
            "latitude": [44.83, 44.84, 44.83],
            "longitude": [-0.58, -0.57, -0.58],
        }
    )


def test_distance_is_zero_at_the_centre_and_correct_for_paris():
    assert distance_km(*CITY_CENTRE) == pytest.approx(0)
    # Bordeaux -> Paris (Notre-Dame) is about 499 km as the crow flies
    assert distance_km(48.853, 2.3499) == pytest.approx(499, abs=5)


def test_features_never_include_the_price_the_date_or_the_id():
    forbidden = {"valeur_fonciere", "prix_m2", "date_mutation", "id_mutation"}
    assert forbidden.isdisjoint(FEATURES)
    assert list(build_features(sample_sales()).columns) == FEATURES


def test_binary_features():
    features = build_features(sample_sales())
    assert features["is_house"].tolist() == [0, 1, 0]
    assert features["has_outbuilding"].tolist() == [0, 1, 1]


def test_features_of_a_row_do_not_depend_on_the_other_rows():
    sales = sample_sales()
    on_all_rows = build_features(sales).loc[[2]]
    on_one_row = build_features(sales.loc[[2]])
    pd.testing.assert_frame_equal(on_all_rows, on_one_row)


def test_homes_at_the_same_coordinates_share_a_building_id():
    ids = building_ids(sample_sales())
    assert ids[0] == ids[2]
    assert ids[0] != ids[1]
