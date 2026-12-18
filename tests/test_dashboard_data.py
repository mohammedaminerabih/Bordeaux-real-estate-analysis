from pathlib import Path

import pytest

from dashboard_data import load_results
from features import FEATURES
from train import MODELS

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def test_tracked_result_files_are_complete_and_consistent():
    results = load_results(RESULTS_DIR)

    test = results["test"]
    assert set(test["model"]) == set(MODELS)
    assert test["retained"].sum() == 1
    cv = results["cross_validation"]
    assert len(cv) == len(MODELS) * cv["fold"].nunique()
    assert sorted(results["importance"]["feature"]) == sorted(FEATURES)


def test_retained_model_is_the_best_in_cross_validation():
    results = load_results(RESULTS_DIR)
    best = results["cross_validation"].groupby("model")["mae"].mean().idxmin()
    retained = results["test"].loc[results["test"]["retained"], "model"].item()
    assert retained == best


def test_missing_result_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="test_2025.csv"):
        load_results(tmp_path)
