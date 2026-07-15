import numpy as np
from src.preprocessing import fit_scaler, transform_windows


def test_scaler_fit_transform():
    windows = np.random.rand(10, 14, 3) * 100
    scaler = fit_scaler(windows)
    scaled = transform_windows(windows, scaler)
    assert scaled.min() >= -1e-6
    assert scaled.max() <= 1 + 1e-6
