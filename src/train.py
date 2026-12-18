"""Compare 4 models on 2024 sales, then test them once on 2025

Run from the project root, after preprocessing.py and data_cleaning.py:
    python src/train.py

- model choice: 5-fold CV on 2024 grouped by building (a building is never in
  two folds), the lowest mean MAE wins
- test: each model is refit on all of 2024 and scored on 2025, which is not
  used for any choice

Writes:
    results/cv_2024.csv                  scores per model and fold
    results/test_2025.csv                2025 scores + 95% bootstrap CI of the MAE
    results/permutation_importance.csv   what the retained model relies on (2025)
    models/retained_model.joblib         used by error_analysis.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from config import (
    MODELS_DIR,
    N_FOLDS,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET,
    TEST_YEAR,
    TRAIN_YEAR,
    clean_data,
)
from features import FEATURES, build_features, building_ids

# set by hand, no search (yet)
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 20,
    "max_features": "sqrt",
    "min_samples_leaf": 5,
    "random_state": RANDOM_STATE,
}
GB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.1,
    "max_depth": 3,
    "random_state": RANDOM_STATE,
}

# lambdas so that every fit starts from a fresh, unfitted model
MODELS = {
    "Median baseline": lambda: DummyRegressor(strategy="median"),
    "Linear regression": lambda: LinearRegression(),
    "Random Forest": lambda: RandomForestRegressor(**RF_PARAMS, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(**GB_PARAMS),
}
RETAINED_MODEL_PATH = MODELS_DIR / "retained_model.joblib"


def load_year(year: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """X, y and building ids for one year of cleaned sales"""
    sales = pd.read_csv(clean_data(year))
    return build_features(sales), sales[TARGET], building_ids(sales)


def scores(y_true, y_pred) -> dict[str, float]:
    """MAE and RMSE in €/m², R²"""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }


def cross_validate(X: pd.DataFrame, y: pd.Series, buildings: pd.Series) -> pd.DataFrame:
    """Scores per model and fold, all sales of a building stay in the same fold"""
    rows = []
    folds = GroupKFold(n_splits=N_FOLDS).split(X, y, groups=buildings)
    for fold, (train_idx, valid_idx) in enumerate(folds, start=1):
        for name, make_model in MODELS.items():
            model = make_model().fit(X.iloc[train_idx], y.iloc[train_idx])
            predictions = model.predict(X.iloc[valid_idx])
            rows.append({"model": name, "fold": fold, **scores(y.iloc[valid_idx], predictions)})
    return pd.DataFrame(rows)


def mae_interval(y_true, y_pred, n_resamples: int = 1000) -> tuple[float, float]:
    """95% bootstrap CI of the MAE (test errors resampled with replacement)"""
    errors = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    rng = np.random.default_rng(RANDOM_STATE)
    resampled_maes = rng.choice(errors, size=(n_resamples, len(errors))).mean(axis=1)
    low, high = np.percentile(resampled_maes, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    X_train, y_train, buildings = load_year(TRAIN_YEAR)
    X_test, y_test, _ = load_year(TEST_YEAR)
    print(f"{len(X_train):,} sales in {TRAIN_YEAR}, {len(X_test):,} in {TEST_YEAR}")

    cv = cross_validate(X_train, y_train, buildings)
    cv_summary = cv.groupby("model", sort=False)[["mae", "r2"]].agg(["mean", "std"])
    print(f"\nCross-validation on {TRAIN_YEAR} (grouped by building):\n{cv_summary.round(3)}")
    retained = cv.groupby("model")["mae"].mean().idxmin()
    print(f"\nRetained model: {retained}")

    # 2025 is only used from here: refit each model on all of 2024, then score it
    models = {name: make_model().fit(X_train, y_train) for name, make_model in MODELS.items()}
    rows = []
    for name, model in models.items():
        predictions = model.predict(X_test)
        low, high = mae_interval(y_test, predictions)
        rows.append(
            {
                "model": name,
                "retained": name == retained,
                "n_train": len(X_train),
                "n_test": len(X_test),
                **scores(y_test, predictions),
                "mae_ci_low": low,
                "mae_ci_high": high,
            }
        )
    test = pd.DataFrame(rows)
    print(f"\nTest on {TEST_YEAR}:\n{test.drop(columns=['n_train', 'n_test']).round(3)}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(models[retained], RETAINED_MODEL_PATH)
    importance = permutation_importance(
        models[retained],
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    cv.to_csv(RESULTS_DIR / f"cv_{TRAIN_YEAR}.csv", index=False, float_format="%.4f")
    test.to_csv(RESULTS_DIR / f"test_{TEST_YEAR}.csv", index=False, float_format="%.4f")
    pd.DataFrame(
        {
            "feature": FEATURES,
            "mae_increase": importance.importances_mean,
            "std": importance.importances_std,
        }
    ).sort_values("mae_increase", ascending=False).to_csv(
        RESULTS_DIR / "permutation_importance.csv", index=False, float_format="%.2f"
    )


if __name__ == "__main__":
    main()
