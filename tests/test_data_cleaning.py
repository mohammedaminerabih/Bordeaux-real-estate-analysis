import pandas as pd
import pytest

from data_cleaning import check_one_price_per_sale, clean

BASE_ROW = {
    "id_mutation": "2024-1",
    "date_mutation": "2024-03-01",
    "nature_mutation": "Vente",
    "valeur_fonciere": 400_000.0,
    "type_local": "Maison",
    "code_postal": 33000,
    "id_parcelle": "33063000AB0001",
    "lot1_numero": None,
    "surface_reelle_bati": 80.0,
    "nombre_pieces_principales": 4,
    "nature_culture": "sols",
    "surface_terrain": 300.0,
    "latitude": 44.84,
    "longitude": -0.58,
}


def dvf_rows(*changes: dict) -> pd.DataFrame:
    """BASE_ROW with each dict of changes applied, one row per dict"""
    return pd.DataFrame([{**BASE_ROW, **change} for change in changes])


def test_a_home_repeated_on_several_land_rows_is_counted_once():
    # DVF repeats the house once per land use of the plot
    rows = dvf_rows({}, {"nature_culture": "jardins", "surface_terrain": 200.0})
    sale = clean(rows).iloc[0]

    assert sale["surface_reelle_bati"] == 80  # not 160
    assert sale["prix_m2"] == 5_000
    assert sale["land_m2"] == 500  # both land uses


def test_outbuilding_is_flagged_and_does_not_count_as_a_home():
    rows = dvf_rows(
        {},
        {"type_local": "Dépendance", "surface_reelle_bati": None, "nombre_pieces_principales": 0},
    )
    sale = clean(rows).iloc[0]
    assert bool(sale["has_outbuilding"])
    assert sale["surface_reelle_bati"] == 80


def test_sales_of_several_homes_are_left_out():
    rows = dvf_rows(
        {}, {"type_local": "Appartement", "surface_reelle_bati": 40.0, "lot1_numero": 12}
    )
    assert clean(rows).empty


def test_two_identical_rows_are_two_homes_sold_together():
    # same description and same land use = two identical flats, not one flat twice
    flat = {"type_local": "Appartement", "surface_reelle_bati": 40.0}
    assert clean(dvf_rows(flat, flat)).empty


def test_sale_with_two_different_prices_is_refused():
    with pytest.raises(ValueError, match="several prices"):
        check_one_price_per_sale(dvf_rows({}, {"valeur_fonciere": 350_000.0}))


def test_non_sales_and_implausible_prices_are_removed():
    assert clean(dvf_rows({"nature_mutation": "Echange"})).empty
    assert clean(dvf_rows({"valeur_fonciere": 20_000.0})).empty  # 250 €/m²
