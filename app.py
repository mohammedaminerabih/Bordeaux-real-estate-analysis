"""Streamlit dashboard for the saved analysis and model results

Run from the project root:
    streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard_data import load_results

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = {"MAE (€/m²)": "mae", "RMSE (€/m²)": "rmse", "R²": "r2"}
CHARTS = {
    "Price distribution": ("price_distribution.png", "Price per m² of the cleaned 2024 sales."),
    "Price by property type": ("price_by_property_type.png", "Houses and apartments, 2024."),
    "Price by postal code": (
        "price_by_postal_code.png",
        "Median price per m² by postal code, 2024.",
    ),
    "Correlations": ("correlation_heatmap.png", "Descriptive correlations, not causal effects."),
    "Residuals: histogram": ("residuals_histogram.png", "Errors of the model on 2025 sales."),
    "Residuals vs actual price": ("residuals_vs_actual.png", "Errors grow at both price ends."),
    "Residuals vs prediction": ("residuals_vs_predicted.png", "Errors against predictions."),
    "Residuals vs features": ("residuals_vs_key_features.png", "Errors against key inputs."),
}

st.set_page_config(page_title="Bordeaux Real Estate Analysis", page_icon="🏡", layout="wide")


@st.cache_data
def dashboard_data():
    return load_results(RESULTS)


try:
    results = dashboard_data()
except (FileNotFoundError, pd.errors.ParserError) as error:
    st.error(f"Dashboard results are incomplete: {error}")
    st.stop()

test = results["test"]
cv = results["cross_validation"]
importance = results["importance"]
retained = test.loc[test["retained"]].iloc[0]

st.title("Bordeaux real-estate analysis")
st.caption("DVF · Bordeaux · models chosen on 2024 sales, tested on 2025 sales")
page = st.sidebar.radio("Explore the project", ["Overview", "Explore the data", "Model evaluation"])
st.sidebar.markdown("---")
st.sidebar.caption("This dashboard reports results; it does not value individual homes.")

if page == "Overview":
    st.markdown(
        "Estimating the price per m² of a Bordeaux house or apartment from what a listing "
        "shows: surface, rooms, type, outbuilding, plot area and location."
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("2024 sales (training)", f"{retained['n_train']:,}")
    col2.metric("2025 sales (test)", f"{retained['n_test']:,}")
    col3.metric(f"{retained['model']} MAE, 2025", f"{retained['mae']:,.0f} €/m²")
    col4.metric(f"{retained['model']} R², 2025", f"{retained['r2']:.2f}")

    st.subheader("Test on 2025 sales")
    st.dataframe(
        test[["model", "mae", "mae_ci_low", "mae_ci_high", "rmse", "r2"]],
        hide_index=True,
        width="stretch",
        column_config={
            "model": "Model",
            "mae": st.column_config.NumberColumn("MAE (€/m²)", format="%.0f"),
            "mae_ci_low": st.column_config.NumberColumn("MAE 95 % low", format="%.0f"),
            "mae_ci_high": st.column_config.NumberColumn("MAE 95 % high", format="%.0f"),
            "rmse": st.column_config.NumberColumn("RMSE (€/m²)", format="%.0f"),
            "r2": st.column_config.NumberColumn("R²", format="%.3f"),
        },
    )
    st.info(
        "The model was chosen by cross-validation on 2024 sales only. The 2025 sales were "
        "used once, at the end, so they measure performance on a year the model has not seen."
    )

elif page == "Explore the data":
    choice = st.selectbox("Choose a chart", list(CHARTS))
    filename, caption = CHARTS[choice]
    image_path = FIGURES / filename
    if image_path.is_file():
        st.image(str(image_path), caption=caption, width="stretch")
    else:
        st.warning(f"Chart not found: {image_path.relative_to(ROOT)}")

else:
    st.subheader("Test on 2025 sales")
    label = st.selectbox("Compare models by", list(METRICS))
    st.bar_chart(test.set_index("model")[[METRICS[label]]], y_label=label)

    st.subheader("Cross-validation on 2024 sales (a building never sits in two folds)")
    cv_label = st.selectbox("Cross-validation metric", list(METRICS))
    st.line_chart(
        cv.pivot(index="fold", columns="model", values=METRICS[cv_label]), y_label=cv_label
    )

    st.subheader("What the retained model relies on")
    st.caption(
        "Permutation importance on 2025 sales: how much the MAE rises when one input is "
        "shuffled. It measures reliance, not causal effect."
    )
    st.bar_chart(importance, x="feature", y="mae_increase", horizontal=True, sort="-mae_increase")
