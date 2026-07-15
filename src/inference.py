import torch
import numpy as np
from pathlib import Path
from src import config
from src.model import LSTMAutoencoder
from src.preprocessing import transform_windows


def load_trained_model(model_path: str = None):
    if model_path is None:
        model_path = f"{config.MODEL_DIR}/lstm_autoencoder.pt"

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Trained model not found at {model_file}")

    model = LSTMAutoencoder(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)
    model.load_state_dict(torch.load(model_file, map_location=config.DEVICE))
    model.eval()
    return model


def predict_anomaly(raw_values: np.ndarray, model, scaler, threshold: float):
    """
    raw_values shape: (window_size, n_features) - ek single 14-day window
    Return: (is_anomaly: bool, error: float, reconstructed: np.ndarray)
    """
    window = np.expand_dims(raw_values, axis=0)         # (1, window_size, n_features)
    scaled = transform_windows(window, scaler)
    x = torch.tensor(scaled, dtype=torch.float32).to(config.DEVICE)

    with torch.no_grad():
        reconstructed = model(x)
        error = torch.mean((reconstructed - x) ** 2).item()

    is_anomaly = error > threshold
    return is_anomaly, error, reconstructed.cpu().numpy()[0]
