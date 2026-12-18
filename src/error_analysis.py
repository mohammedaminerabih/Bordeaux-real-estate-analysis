"""Where the retained model gets it wrong on 2025 sales

Run from the project root, after train.py (it saves the model):
    python src/error_analysis.py

Writes results/errors_by_price.csv (mean error per price quintile) and the
residual plots in results/figures/
"""

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from config import FIGURES_DIR, RESULTS_DIR, TEST_YEAR
from train import RETAINED_MODEL_PATH, load_year

RESIDUAL_LABEL = "Residual (actual − predicted), €/m²"
KEY_FEATURES = ["surface_reelle_bati", "distance_to_centre_km", "land_m2"]


def save(figure, filename: str) -> None:
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(figure)


def scatter(ax, x, residuals, xlabel: str) -> None:
    ax.scatter(x, residuals, alpha=0.3, s=8)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(RESIDUAL_LABEL)


def main() -> None:
    X_test, y_test, _ = load_year(TEST_YEAR)
    predictions = joblib.load(RETAINED_MODEL_PATH).predict(X_test)
    residuals = y_test - predictions

    quintile = pd.qcut(y_test, 5, labels=["1 (cheapest)", "2", "3", "4", "5 (dearest)"])
    by_price = (
        pd.DataFrame({"price_quintile": quintile, "residual": residuals, "error": residuals.abs()})
        .groupby("price_quintile", observed=True)
        .agg(sales=("residual", "size"), mean_residual=("residual", "mean"), mae=("error", "mean"))
    )
    by_price.to_csv(RESULTS_DIR / "errors_by_price.csv", float_format="%.0f")
    print(f"Mean residual {residuals.mean():.0f} €/m²\n{by_price.round(0)}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8")

    figure, ax = plt.subplots(figsize=(10, 6))
    ax.hist(residuals, bins=40, edgecolor="black", alpha=0.7)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel(RESIDUAL_LABEL)
    ax.set_ylabel("Number of sales")
    ax.set_title(f"Distribution of residuals on {TEST_YEAR} sales")
    save(figure, "residuals_histogram.png")

    figure, ax = plt.subplots(figsize=(10, 6))
    scatter(ax, predictions, residuals, "Predicted price, €/m²")
    ax.set_title("Residuals vs predicted price")
    save(figure, "residuals_vs_predicted.png")

    figure, ax = plt.subplots(figsize=(10, 6))
    scatter(ax, y_test, residuals, "Actual price, €/m²")
    ax.set_title("Residuals vs actual price: cheap homes are over-estimated, dear ones under")
    save(figure, "residuals_vs_actual.png")

    figure, axes = plt.subplots(1, len(KEY_FEATURES), figsize=(5 * len(KEY_FEATURES), 5))
    for ax, feature in zip(axes, KEY_FEATURES, strict=True):
        scatter(ax, X_test[feature], residuals, feature)
        ax.set_title(f"Residuals vs {feature}")
    save(figure, "residuals_vs_key_features.png")
    print("Saved results/errors_by_price.csv and the residual plots in results/figures/")


if __name__ == "__main__":
    main()
