"""Bordeaux DVF rows -> one row per sale of a single home

Run from the project root, after preprocessing.py:
    python src/data_cleaning.py

DVF writes a sale ("mutation") as one row per property and per land use of the
plot, and every row repeats the full price. A house on a plot with "sols" and
"jardins" shows up twice with only the land use changing. It is still one house,
counting it twice would halve its price per m². Rows that are identical including
the land use are different homes, e.g. two identical flats sold together.

Only sales of exactly one house or flat are kept, since price per m² makes sense
for those. Bulk sales, land only, outbuildings only and homes with no built surface
are dropped
"""

import pandas as pd

from config import TARGET, TEST_YEAR, TRAIN_YEAR, bordeaux_data, clean_data

HOME_TYPES = ["Maison", "Appartement"]
# columns that describe one home
HOME_KEY = [
    "id_mutation",
    "id_parcelle",
    "lot1_numero",
    "type_local",
    "surface_reelle_bati",
    "nombre_pieces_principales",
]
# one piece of land
LAND_KEY = ["id_mutation", "id_parcelle", "nature_culture", "surface_terrain"]
SALE_COLUMNS = [
    "id_mutation",
    "date_mutation",
    "valeur_fonciere",
    "type_local",
    "code_postal",
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "latitude",
    "longitude",
]
MIN_PRICE_M2, MAX_PRICE_M2 = 500, 15_000  # €/m², both excluded
MAX_SURFACE_M2 = 500  # above that it is mostly not housing


def check_one_price_per_sale(rows: pd.DataFrame) -> None:
    """Raise if the rows of a sale have different prices, rather than picking one"""
    prices_per_sale = rows.groupby("id_mutation")["valeur_fonciere"].nunique()
    inconsistent = prices_per_sale[prices_per_sale > 1]
    if not inconsistent.empty:
        raise ValueError(f"Sales with several prices: {inconsistent.index[:10].tolist()}")


def homes_per_sale(homes: pd.DataFrame) -> pd.Series:
    """Number of homes in each sale

    Rows with the same home description come once per home and per land use,
    so homes = rows / distinct land uses
    """
    land_use = (
        homes["nature_culture"].fillna("none")
        + "|"
        + homes["surface_terrain"].fillna(0).astype(str)
    )
    rows_per_home = homes.assign(land_use=land_use).groupby(HOME_KEY, dropna=False)["land_use"]
    homes_per_description = rows_per_home.size() / rows_per_home.nunique()
    return homes_per_description.groupby(level="id_mutation").sum()


def single_home_sales(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per "Vente" with exactly one home

    Also adds what a listing would show: has_outbuilding (garage, parking, cellar)
    and land_m2, the land sold with the home
    """
    rows = rows[(rows["nature_mutation"] == "Vente") & rows["valeur_fonciere"].notna()]
    check_one_price_per_sale(rows)

    homes = rows[rows["type_local"].isin(HOME_TYPES)]
    count = homes_per_sale(homes)
    single = homes[homes["id_mutation"].isin(count.index[count == 1])]
    # all rows of a single-home sale describe the same home, keep the first
    sales = single.drop_duplicates("id_mutation")[SALE_COLUMNS].set_index("id_mutation")

    is_outbuilding = rows["type_local"].eq("Dépendance")
    sales["has_outbuilding"] = is_outbuilding.groupby(rows["id_mutation"]).any()
    land = rows.dropna(subset=["surface_terrain"]).drop_duplicates(LAND_KEY)
    sales["land_m2"] = land.groupby("id_mutation")["surface_terrain"].sum()
    sales["land_m2"] = sales["land_m2"].fillna(0)
    return sales.reset_index()


def add_price_per_m2(sales: pd.DataFrame) -> pd.DataFrame:
    """Target = sale price / built surface"""
    sales = sales[sales["surface_reelle_bati"] > 0].copy()
    sales[TARGET] = sales["valeur_fonciere"] / sales["surface_reelle_bati"]
    return sales


def remove_outliers(sales: pd.DataFrame) -> pd.DataFrame:
    """Drop implausible prices/surfaces and sales with no rooms or coordinates"""
    return sales[
        sales[TARGET].between(MIN_PRICE_M2, MAX_PRICE_M2, inclusive="neither")
        & (sales["surface_reelle_bati"] <= MAX_SURFACE_M2)
        & (sales["nombre_pieces_principales"] > 0)
        & sales["latitude"].notna()
        & sales["longitude"].notna()
    ]


def clean(rows: pd.DataFrame) -> pd.DataFrame:
    """Raw Bordeaux rows -> one row per single-home sale"""
    return remove_outliers(add_price_per_m2(single_home_sales(rows)))


def main() -> None:
    for year in (TRAIN_YEAR, TEST_YEAR):
        rows = pd.read_csv(bordeaux_data(year), low_memory=False)
        sales = clean(rows)
        sales.to_csv(clean_data(year), index=False)
        median = sales[TARGET].median()
        print(f"{year}: {len(rows):,} rows -> {len(sales):,} sales, median {median:,.0f} €/m²")


if __name__ == "__main__":
    main()
