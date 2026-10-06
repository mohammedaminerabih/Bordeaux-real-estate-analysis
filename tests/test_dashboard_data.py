import unittest
from pathlib import Path

from src.dashboard_data import (
    load_feature_importances,
    load_model_metrics,
    load_run_metadata,
    parse_metrics_text,
)

class DashboardMetricsTests(unittest.TestCase):
    def test_parses_training_and_test_metrics(self):
        report = """Training Set:
MAE: 10.50 €/m²
RMSE: 14.25 €/m²
R²: 0.2500

Test Set:
MAE: 12.75 €/m²
RMSE: 17.50 €/m²
R²: 0.1250
"""
        parsed = parse_metrics_text(report, "Example Model")

        self.assertEqual(parsed["train_mae"], 10.5)
        self.assertEqual(parsed["test_rmse"], 17.5)
        self.assertEqual(parsed["test_r2"], 0.125)

    def test_parses_negative_dummy_r2_and_leaves_train_metrics_empty(self):
        report = """Median Dummy Baseline:
Test MAE: 20.00 €/m²
Test RMSE: 30.00 €/m²
Test R²: -0.0060
"""
        parsed = parse_metrics_text(report, "Median Dummy")

        self.assertEqual(parsed["test_mae"], 20.0)
        self.assertEqual(parsed["test_r2"], -0.006)
        self.assertTrue(parsed["train_mae"] != parsed["train_mae"])  # NaN

    def test_current_tracked_result_files_load_for_the_dashboard(self):
        results_dir = Path(__file__).resolve().parents[1] / "results"

        metrics = load_model_metrics(results_dir).set_index("model")
        metadata = load_run_metadata(results_dir / "rf_metrics.txt")
        importances = load_feature_importances(results_dir / "rf_metrics.txt")

        self.assertEqual(len(metrics), 4)
        self.assertAlmostEqual(metrics.loc["Random Forest", "test_mae"], 846.80)
        self.assertEqual(metadata["Total Samples"], 3923)
        self.assertEqual(len(importances), 10)


if __name__ == "__main__":
    unittest.main()