"""Model inputs, only things you would know when the home is listed

Each feature comes from its own row and nothing is fitted here, so no
information can leak from one sale to another.

valeur_fonciere (the price) and date_mutation (only known once the deed is
signed) are never used
"""

import numpy as np
import pandas as pd

# Place de la Bourse as the city centre
CITY_CENTRE = (44.8378, -0.5792)
EARTH_RADIUS_KM = 6371.0

FEATURES = [
    "surface_reelle_bati",  # built surface, m²
    "nombre_pieces_principales",  # main rooms
    "is_house",  # 1 = house, 0 = flat
    "has_outbuilding",  # garage, parking or cellar in the same sale
    "land_m2",  # garden etc., 0 if none (95% of houses have some, 1% of flats)
    "latitude",
    "longitude",
    "distance_to_centre_km",
]


def distance_km(lat, lon, lat0=CITY_CENTRE[0], lon0=CITY_CENTRE[1]):
    """Haversine distance in km from (lat0, lon0), works on arrays too"""
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def build_features(sales: pd.DataFrame) -> pd.DataFrame:
    """Feature table for cleaned sales, columns in FEATURES order"""
    features = pd.DataFrame(index=sales.index)
    features["surface_reelle_bati"] = sales["surface_reelle_bati"]
    features["nombre_pieces_principales"] = sales["nombre_pieces_principales"]
    features["is_house"] = (sales["type_local"] == "Maison").astype(int)
    features["has_outbuilding"] = sales["has_outbuilding"].astype(int)
    features["land_m2"] = sales["land_m2"]
    features["latitude"] = sales["latitude"]
    features["longitude"] = sales["longitude"]
    features["distance_to_centre_km"] = distance_km(sales["latitude"], sales["longitude"])
    return features[FEATURES]


def building_ids(sales: pd.DataFrame) -> pd.Series:
    """Building id = rounded coordinates (DVF geocodes homes to their plot)

    Used for the grouped CV, so a home is never scored while its neighbours
    from the same building are in training
    """
    return sales["latitude"].round(6).astype(str) + "," + sales["longitude"].round(6).astype(str)
