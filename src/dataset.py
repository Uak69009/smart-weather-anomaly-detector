import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class WeatherWindowDataset(Dataset):
    """Har item ek (window, window) pair hai - kyunki autoencoder input ko hi reconstruct karta hai."""

    def __init__(self, windows: np.ndarray):
        self.windows = torch.tensor(windows, dtype=torch.float32)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        x = self.windows[idx]
        return x, x  # input == target (reconstruction task)


def get_dataloader(windows: np.ndarray, batch_size: int, shuffle: bool = True) -> DataLoader:
    dataset = WeatherWindowDataset(windows)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
