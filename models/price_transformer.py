import torch
from torch import nn

class PriceTransformer(nn.Module):
    def __init__(self, features=16, d_model=256, heads=8, layers=4):
        super().__init__()
        self.embedding = nn.Linear(features, d_model)
        self.position = nn.Parameter(torch.zeros(1, 30, d_model))

        encoder = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder, num_layers=layers, enable_nested_tensor=False
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2)
        )

    def forward(self, x):
        x = self.embedding(x) + self.position[:, :x.size(1)]
        x = self.encoder(x)
        return self.classifier(x[:, -1])
