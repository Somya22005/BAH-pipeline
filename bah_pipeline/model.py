"""
Conv1D + Transformer model with data augmentation for exoplanet detection.
Track 1 of the BAH Pipeline.

Architecture:
  Input (2048 × 1) → Conv1D(32) → Conv1D(64) → TransformerEncoder ×2 → GAP → Dense(64) → Dense(2)
"""
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for 1D sequences."""
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class SqueezeExcitation1D(nn.Module):
    """Channel attention block to let the network focus on important filters."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        # x: (B, C, L)
        scale = x.mean(dim=2)  # (B, C) global average pool
        scale = torch.relu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale.unsqueeze(2)


class Conv1DTransformerNet(nn.Module):
    """
    Hybrid Conv1D + Transformer architecture for exoplanet transit detection.
    """
    def __init__(self, input_len=2048, num_classes=2, dropout_rate=0.15,
                 nhead=4, num_transformer_layers=2, ff_dim=128):
        super().__init__()

        # Conv Block 1: (B, 1, 2048) -> (B, 32, 512)
        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm1d(32)
        self.se1 = SqueezeExcitation1D(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Conv Block 2: (B, 32, 512) -> (B, 64, 128)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.se2 = SqueezeExcitation1D(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Transformer: operates on (B, 128, 64)
        self.d_model = 64
        self.pos_encoder = PositionalEncoding(d_model=self.d_model, max_len=512)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout_rate,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers
        )
        self.layer_norm = nn.LayerNorm(self.d_model)

        # Classification head
        self.fc1 = nn.Linear(64, 64)
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (B, 2048, 1) -> transpose to (B, 1, 2048)
        if x.dim() == 3 and x.size(-1) == 1:
            x = x.transpose(1, 2)

        # Conv blocks with Squeeze-Excitation
        x = self.pool1(self.se1(torch.relu(self.bn1(self.conv1(x)))))
        x = self.pool2(self.se2(torch.relu(self.bn2(self.conv2(x)))))

        # Transformer: (B, 64, seq) -> (B, seq, 64)
        x = x.transpose(1, 2)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = self.layer_norm(x)

        # Global Average Pooling
        x = torch.mean(x, dim=1)

        # Dense head
        x = self.dropout(self.relu_fc(self.fc1(x)))
        return self.fc2(x)


class ExoplanetDataset(Dataset):
    """PyTorch Dataset for resampled light curves."""
    def __init__(self, npz_path, augment_fn=None):
        data = np.load(npz_path)
        self.X = data['X'].astype(np.float32)   # (N, 2048, 1)
        self.y = data['y'].astype(np.int64)      # (N,)
        self.augment_fn = augment_fn

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].squeeze()  # (2048,)
        if self.augment_fn is not None:
            x = self.augment_fn(x)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)  # (2048, 1)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y
