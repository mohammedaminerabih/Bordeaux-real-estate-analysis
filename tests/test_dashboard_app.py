from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def open_page(page: str | None = None) -> AppTest:
    app = AppTest.from_file(APP_PATH).run(timeout=20)
    if page is not None:
        app.sidebar.radio[0].set_value(page).run(timeout=20)
    assert len(app.exception) == 0
    return app


def test_overview_page_renders():
    app = open_page()
    assert any("Bordeaux real-estate analysis" in title.value for title in app.title)


def test_model_evaluation_page_renders_its_charts():
    app = open_page("Model evaluation")
    assert len(app.selectbox) == 2
    assert app.selectbox[0].value == "MAE (€/m²)"


def test_data_page_loads_a_saved_figure():
    app = open_page("Explore the data")
    assert len(app.selectbox) == 1
    assert app.selectbox[0].value == "Price distribution"
