"""Load the result files shown by the Streamlit dashboard"""

from pathlib import Path

import pandas as pd

RESULT_FILES = {
    "test": "test_2025.csv",
    "cross_validation": "cv_2024.csv",
    "importance": "permutation_importance.csv",
}


def load_results(results_dir: Path) -> dict[str, pd.DataFrame]:
    """Return the 2025 test scores, the 2024 cross-validation folds and the importances"""
    results = {}
    for key, filename in RESULT_FILES.items():
        path = Path(results_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing result file: {path}")
        results[key] = pd.read_csv(path)
    return results
