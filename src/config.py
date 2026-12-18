"""Paths and settings shared by every script, defined in one place"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# models are developed on 2024 sales only, then tested once on 2025 sales
TRAIN_YEAR = 2024
TEST_YEAR = 2025

DVF_URL = "https://files.data.gouv.fr/geo-dvf/latest/csv/{year}/departements/33.csv.gz"
BORDEAUX_INSEE_CODE = "33063"

TARGET = "prix_m2"
N_FOLDS = 5
RANDOM_STATE = 42


def raw_data(year: int) -> Path:
    """Raw DVF file for Gironde (department 33)"""
    return PROJECT_ROOT / "data" / "raw" / f"33_{year}.csv"


def bordeaux_data(year: int) -> Path:
    """Bordeaux rows only"""
    return PROJECT_ROOT / "data" / "processed" / f"bordeaux_{year}.csv"


def clean_data(year: int) -> Path:
    """Cleaned sales, one row per sale"""
    return PROJECT_ROOT / "data" / "processed" / f"bordeaux_clean_{year}.csv"
