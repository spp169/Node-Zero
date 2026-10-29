"""Market-only baseline. All 30 input days must precede the target day."""
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class ModelConfig:
    features: int = 16  # Placeholder count: agree on feature names before real data.
    window: int = 30
    width: int = 256
    heads: int = 8
    layers: int = 4
    dropout: float = 0.1


class MarketTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.project = nn.Linear(config.features, config.width)
        self.position = nn.Parameter(torch.empty(1, config.window, config.width))
        nn.init.normal_(self.position, std=0.02)
        # Construct separate layers so each receives its own random initialization.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                config.width, config.heads, dim_feedforward=4 * config.width,
                dropout=config.dropout, activation='gelu', batch_first=True,
                norm_first=True,
            ) for _ in range(config.layers)
        ])
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, 3)  # DOWN=0, FLAT=1, UP=2

    def forward(self, market):
        if market.ndim != 3 or tuple(market.shape[1:]) != (
            self.config.window, self.config.features
        ):
            raise ValueError('Expected market shape [batch, window, features]')
        hidden = self.project(market) + self.position
        for layer in self.layers:
            hidden = layer(hidden)
        # Bidirectional attention is allowed: every input day is already historical.
        return self.head(self.norm(hidden[:, -1]))


def movement_labels(returns):
    """Provisional thresholds: exactly -0.005 and +0.0055 are FLAT."""
    labels = torch.ones_like(returns, dtype=torch.long)
    labels[returns < -0.005] = 0
    labels[returns > 0.0055] = 2
    return labels
