import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
from src import config


def fit_scaler(train_windows: np.ndarray) -> MinMaxScaler:
    """
    Scaler ko sirf training data pe fit karta hai (data leakage avoid karne ke liye).
    train_windows shape: (n_windows, window_size, n_features)
    """
    n_windows, window_size, n_features = train_windows.shape
    flat = train_windows.reshape(-1, n_features)

    scaler = MinMaxScaler()
    scaler.fit(flat)
    return scaler


def transform_windows(windows: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    n_windows, window_size, n_features = windows.shape
    flat = windows.reshape(-1, n_features)
    scaled_flat = scaler.transform(flat)
    return scaled_flat.reshape(n_windows, window_size, n_features)


def save_scaler(scaler: MinMaxScaler, path: str = None):
    if path is None:
        path = config.SCALER_PATH
    joblib.dump(scaler, path)


def load_scaler(path: str = None) -> MinMaxScaler:
    if path is None:
        path = config.SCALER_PATH
    return joblib.load(path)


def train_test_split_windows(windows: np.ndarray, train_split: float = None):
    if train_split is None:
        train_split = config.TRAIN_SPLIT

    split_idx = int(len(windows) * train_split)
    train_windows = windows[:split_idx]
    test_windows = windows[split_idx:]
    return train_windows, test_windows
