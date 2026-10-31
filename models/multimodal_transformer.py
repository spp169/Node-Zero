import torch
from torch import nn


class MultimodalTransformer(nn.Module):
    def __init__(
        self,
        market_features=16,
        market_window=30,
        news_features=768,
        d_model=256,
        num_heads=8,
        num_layers=4,
        dropout=0.1,
        num_classes=2,
    ):
        super().__init__()

        self.market_window = market_window
        self.market_features = market_features

        self.market_projection = nn.Linear(
            market_features, d_model
        )

        self.position = nn.Parameter(
            torch.zeros(1, market_window, d_model)
        )
        nn.init.normal_(self.position, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.market_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.news_projection = nn.Linear(
            news_features, d_model
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.fusion_norm = nn.LayerNorm(d_model)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, market, news, news_mask):
        if market.ndim != 3 or market.shape[1:] != (
            self.market_window, self.market_features
        ):
            raise ValueError("Unexpected market input shape")

        if news.ndim != 3 or news.shape[:2] != news_mask.shape:
            raise ValueError("Unexpected news input shape")

        market_tokens = self.market_projection(market)
        market_tokens = market_tokens + self.position

        market_hidden = self.market_encoder(market_tokens)

        news_tokens = self.news_projection(news)

        # Fully masked attention can produce NaNs.
        # Allow one zero placeholder for no-news samples.
        safe_mask = news_mask.bool().clone()
        no_news = ~safe_mask.any(dim=1)

        if no_news.any():
            safe_mask[no_news, 0] = True
            news_tokens = news_tokens.clone()
            news_tokens[no_news] = 0

        attended, _ = self.cross_attention(
            query=market_hidden,
            key=news_tokens,
            value=news_tokens,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )

        # Samples with no news follow the market-only pathway.
        attended = attended.masked_fill(
            no_news[:, None, None], 0
        )

        fused = self.fusion_norm(
            market_hidden + attended
        )

        pooled = fused[:, -1]
        return self.classifier(pooled)
