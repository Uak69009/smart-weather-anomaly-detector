import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        _, (hidden, cell) = self.lstm(x)
        # hidden: (num_layers, batch, hidden_dim) -> context vector
        return hidden, cell


class LSTMDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, hidden, cell):
        out, (hidden, cell) = self.lstm(x, (hidden, cell))
        out = self.output_layer(out)
        return out, hidden, cell


class LSTMAutoencoder(nn.Module):
    """
    Encoder poore sequence ko context vector (hidden state) me compress karta hai.
    Decoder us context vector se sequence ko reconstruct karta hai.
    """

    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.encoder = LSTMEncoder(input_dim, hidden_dim, num_layers, dropout)
        self.decoder = LSTMDecoder(input_dim, hidden_dim, num_layers, dropout)

    def forward(self, x):
        batch_size, seq_len, input_dim = x.shape

        hidden, cell = self.encoder(x)

        # Decoder ko step-by-step input dena hai; teacher forcing ke bagair
        # hum decoder input ke liye zeros use karte hain.
        decoder_input = torch.zeros(batch_size, seq_len, input_dim, device=x.device)

        reconstructed, _, _ = self.decoder(decoder_input, hidden, cell)
        return reconstructed
