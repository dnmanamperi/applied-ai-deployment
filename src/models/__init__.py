"""PyTorch Deep Learning Architectures for Smart Grid Forecasting & Anomaly Detection.

Covers:
- Week 4: LayerNorm, Dropout regularization
- Week 6: LSTMForecaster (Recurrent Neural Networks)
- Week 7: TransformerForecaster (Multi-Head Self-Attention + Positional Encoding)
- Week 9: LSTMAutoencoder (Unsupervised sequence reconstruction for anomaly detection)
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, pred_len: int, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(self.dropout(last_hidden))


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_heads: int,
        num_layers: int,
        pred_len: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.input_proj(x))
        h = self.encoder(h)
        h = self.norm(h[:, -1, :])
        return self.head(h)


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        _, (h_n, _) = self.encoder(x)
        latent = h_n[-1].unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder(latent)
        return self.output_proj(dec_out)


def build_model(model_type: str, input_dim: int, pred_len: int, trainer_cfg: dict) -> nn.Module:
    hidden_dim = trainer_cfg.get("hidden_dim", 64)
    num_layers = trainer_cfg.get("num_layers", 2)
    n_heads = trainer_cfg.get("n_heads", 4)
    dropout = trainer_cfg.get("dropout", 0.2)

    m = model_type.lower()
    if m == "lstm":
        return LSTMForecaster(input_dim, hidden_dim, num_layers, pred_len, dropout)
    if m == "transformer":
        return TransformerForecaster(input_dim, hidden_dim, n_heads, num_layers, pred_len, dropout)
    if m == "autoencoder":
        return LSTMAutoencoder(input_dim, hidden_dim, num_layers=1, dropout=dropout)
    raise ValueError(f"Unsupported deep learning model_type: {model_type}")
