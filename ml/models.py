"""Arsitektur model BISINDO: BiLSTM (baseline) dan Transformer Encoder kecil."""
import torch
import torch.nn as nn
from config import NUM_FEATURES, SEQ_LEN


class BisindoBiLSTM(nn.Module):
    def __init__(self, num_classes: int, input_dim: int = NUM_FEATURES, hidden_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 30, 155)
        h = self.proj(x)
        out, _ = self.lstm(h)
        pooled = out.mean(dim=1)
        return self.head(pooled)


class BisindoTransformer(nn.Module):
    def __init__(self, num_classes: int, input_dim: int = NUM_FEATURES, d_model: int = 128):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=256,
            dropout=0.2,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.25),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x) + self.pos_emb[:, : x.size(1), :]
        out = self.encoder(h)
        pooled = out.mean(dim=1)
        return self.head(pooled)
