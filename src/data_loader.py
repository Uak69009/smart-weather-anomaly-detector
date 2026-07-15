import pandas as pd
import numpy as np
from src import config


def _normalize_column_name(column_name: str) -> str:
    return "".join(character for character in column_name.lower().strip() if character.isalnum())


def _resolve_required_columns(dataframe: pd.DataFrame) -> dict[str, str]:
    normalized_lookup = {
        _normalize_column_name(column_name): column_name for column_name in dataframe.columns
    }
    resolved = {}
    for required_column in ["date", *config.FEATURES]:
        normalized_required = _normalize_column_name(required_column)
        if normalized_required not in normalized_lookup:
            raise KeyError(f"Missing required column: {required_column}")
        resolved[required_column] = normalized_lookup[normalized_required]
    return resolved


def load_raw_data(filepath: str) -> pd.DataFrame:
    """CSV load karta hai aur date column ko parse karta hai."""
    df = pd.read_csv(filepath)
    column_mapping = _resolve_required_columns(df)
    df = df.rename(columns={source: target for target, source in column_mapping.items()})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for feature_name in config.FEATURES:
        df[feature_name] = pd.to_numeric(df[feature_name], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[["date"] + config.FEATURES]
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values ko interpolate karta hai (time-series ke liye best)."""
    df[config.FEATURES] = df[config.FEATURES].interpolate(method="linear").bfill().ffill()
    return df


def create_sliding_windows(data: np.ndarray, window_size: int) -> np.ndarray:
    """
    Data ko overlapping windows me todta hai.
    Input shape: (n_samples, n_features)
    Output shape: (n_windows, window_size, n_features)
    """
    windows = []
    for i in range(len(data) - window_size + 1):
        windows.append(data[i:i + window_size])
    return np.array(windows)


def load_and_window(filepath: str, window_size: int = None):
    if window_size is None:
        window_size = config.WINDOW_SIZE

    df = load_raw_data(filepath)
    df = handle_missing_values(df)
    values = df[config.FEATURES].values
    windows = create_sliding_windows(values, window_size)
    return windows, df
