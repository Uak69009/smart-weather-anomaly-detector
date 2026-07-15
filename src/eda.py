from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config, utils
from src.data_loader import handle_missing_values, load_raw_data


def _save_figure(save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_eda(data_path: str, output_dir: str | Path = None) -> pd.DataFrame:
    if output_dir is None:
        output_dir = config.EDA_PLOTS_DIR
    output_dir = Path(output_dir)
    utils.ensure_dirs(output_dir)

    raw_df = load_raw_data(data_path)
    cleaned_df = handle_missing_values(raw_df.copy())

    summary = cleaned_df[config.FEATURES].describe().T
    summary.to_csv(output_dir / "summary_statistics.csv")

    plt.figure(figsize=(8, 4))
    raw_df.isna().sum().plot(kind="bar", color="#c25c5c")
    plt.title("Missing Values by Column")
    plt.ylabel("Count")
    _save_figure(output_dir / "missing_values.png")

    plt.figure(figsize=(12, 6))
    for feature_name in config.FEATURES:
        plt.plot(cleaned_df["date"], cleaned_df[feature_name], label=feature_name)
    plt.title("Weather Features Over Time")
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend()
    _save_figure(output_dir / "features_over_time.png")

    plt.figure(figsize=(8, 6))
    sns.heatmap(cleaned_df[config.FEATURES].corr(), annot=True, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    _save_figure(output_dir / "correlation_heatmap.png")

    melted = cleaned_df[config.FEATURES].melt(var_name="feature", value_name="value")
    plt.figure(figsize=(12, 6))
    sns.histplot(data=melted, x="value", hue="feature", kde=True, element="step", stat="density", common_norm=False)
    plt.title("Feature Distributions")
    _save_figure(output_dir / "feature_distributions.png")

    return cleaned_df