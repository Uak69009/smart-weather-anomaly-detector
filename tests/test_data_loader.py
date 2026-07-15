import numpy as np
from src.data_loader import create_sliding_windows


def test_create_sliding_windows_shape():
    data = np.arange(20 * 3).reshape(20, 3)  # 20 timesteps, 3 features
    windows = create_sliding_windows(data, window_size=14)
    assert windows.shape == (20 - 14 + 1, 14, 3)
