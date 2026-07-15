import torch
from src.model import LSTMAutoencoder


def test_autoencoder_output_shape():
    model = LSTMAutoencoder(input_dim=3, hidden_dim=8, num_layers=1, dropout=0.0)
    x = torch.randn(4, 14, 3)  # batch=4, seq_len=14, features=3
    out = model(x)
    assert out.shape == x.shape
