"""Read the tracked, generated result files used by the Streamlit dashboard."""

from pathlib import Path
import re

import pandas as pd


_NUMBER = r"([-+]?(?:\d+\.?\d*|\.\d+))"


def _section(text, heading):
    lines = text.splitlines()
    heading_line = f"{heading}:"
    for index, line in enumerate(lines):
        if line.strip() != heading_line:
            continue
        section_lines = []
        for content_line in lines[index + 1 :]:
            if not content_line.strip():
                break
            section_lines.append(content_line)
        return "\n".join(section_lines)
    return None


def _metric_values(section):
    if section is None:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}

    values = {}
    for key, label in (("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²")):
        match = re.search(rf"(?m)^{re.escape(label)}:\s*{_NUMBER}", section)
        if not match:
            raise ValueError(f"Could not find {label} in metrics section")
        values[key] = float(match.group(1))
    return values


def parse_metrics_text(text, model_name):
    """Parse a project's metrics text file into a dashboard ready record."""
    train = _metric_values(_section(text, "Training Set"))
    test = _metric_values(_section(text, "Test Set"))

    if model_name == "Median Dummy":
        dummy_values = {}
        for key, label in (("mae", "Test MAE"), ("rmse", "Test RMSE"), ("r2", "Test R²")):
            match = re.search(rf"(?m)^{re.escape(label)}:\s*{_NUMBER}", text)
            if not match:
                raise ValueError(f"Could not find {label} in dummy metrics")
            dummy_values[key] = float(match.group(1))
        test = dummy_values

    return {
        "model": model_name,
        "train_mae": train["mae"],
        "train_rmse": train["rmse"],
        "train_r2": train["r2"],
        "test_mae": test["mae"],
        "test_rmse": test["rmse"],
        "test_r2": test["r2"],
    }


def load_model_metrics(results_dir):
    """Load baseline, tree model, and dummy results from tracked text files."""
    results_dir = Path(results_dir)
    files = [
        ("Median Dummy", results_dir / "baseline_metrics.txt"),
        ("Linear Regression", results_dir / "baseline_metrics.txt"),
        ("Random Forest", results_dir / "rf_metrics.txt"),
        ("Gradient Boosting", results_dir / "gb_metrics.txt"),
    ]

    records = []
    for name, path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing result file: {path}")
        records.append(parse_metrics_text(path.read_text(encoding="utf-8"), name))
    return pd.DataFrame(records)


def load_run_metadata(metrics_path):
    """Read sample and feature counts from the Random Forest result file."""
    text = Path(metrics_path).read_text(encoding="utf-8")
    metadata = {}
    for key in ("Feature Count", "Training Samples", "Test Samples"):
        match = re.search(rf"(?m)^{re.escape(key)}:\s*(\d+)", text)
        if not match:
            raise ValueError(f"Could not find {key} in {metrics_path}")
        metadata[key] = int(match.group(1))
    metadata["Total Samples"] = metadata["Training Samples"] + metadata["Test Samples"]
    return metadata


def load_feature_importances(metrics_path):
    """Read the saved top feature importances from the RF metrics report."""
    text = Path(metrics_path).read_text(encoding="utf-8")
    match = re.search(r"(?ms)^Top 10 Feature Importances:\s*\n(.*)$", text)
    if not match:
        raise ValueError(f"Could not find feature importances in {metrics_path}")

    rows = []
    for feature, value in re.findall(r"(?m)^\s*([^:\n]+):\s*" + _NUMBER, match.group(1)):
        rows.append({"feature": feature.strip(), "importance": float(value)})
    if not rows:
        raise ValueError(f"No feature importance values found in {metrics_path}")
    return pd.DataFrame(rows).sort_values("importance", ascending=True)