import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

class DashboardAppTests(unittest.TestCase):
    def test_overview_renders_without_app_errors(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=20)

        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Bordeaux real-estate analysis" in title.value for title in app.title))

    def test_model_evaluation_page_renders_charts(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        app.sidebar.radio[0].set_value("Model evaluation").run(timeout=20)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.selectbox), 2)
        self.assertEqual(app.selectbox[0].value, "MAE (€/m²)")

    def test_data_exploration_page_loads_saved_figure(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        app.sidebar.radio[0].set_value("Explore the data").run(timeout=20)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(app.selectbox[0].value, "Price distribution")

if __name__ == "__main__":
    unittest.main()