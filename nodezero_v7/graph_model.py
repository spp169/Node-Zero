"""Experimental graph-aware V7 model; separate from frozen V7 implementation."""
import torch
from torch import nn
from torch.nn import functional as F
from nodezero_v2.model import NodeZeroV2


class NodeZeroV7Graph(NodeZeroV2):
    """Retains the V6 price encoder, but guarantees news absent => price state unchanged."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.news_gate = nn.Linear(self.hidden * 2, self.hidden)
        # Begin with small news contributions instead of replacing price features.
        nn.init.zeros_(self.news_gate.weight)
        nn.init.constant_(self.news_gate.bias, -3.0)

    def forward(self, market, news, news_mask, relation, asset_mask=None):
        B, S, T, Fdim = market.shape
        if T > self.price_positions.shape[2]:
            raise ValueError('History longer than configured max_history')
        if relation.ndim == 3:
            if relation.shape != (S, S, 3):
                raise ValueError('Expected [S,S,3] relation tensor')
        elif relation.ndim == 4:
            if relation.shape != (B, S, S, 3):
                raise ValueError('Expected [B,S,S,3] relation tensor')
        else:
            raise ValueError('Expected 3D or 4D relation tensor')
        if news.shape[:2] != (B, S) or news.shape[-1] != self.news_projection[0].in_features:
            raise ValueError('Unexpected news shape')
        if news_mask.shape != news.shape[:3]:
            raise ValueError('news mask mismatch')

        h = self.price_projection(market) + self.price_positions[:, :, :T]
        p = self.price_encoder(h.reshape(B*S, T, self.hidden))[:, -1].reshape(B, S, self.hidden)
        n = self.news_projection(news)
        scores = (self.news_query(p).unsqueeze(2) * self.news_key(n)).sum(-1) / self.hidden**0.5
        mask = news_mask.bool()
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        context = (weights.unsqueeze(-1) * self.news_value(n)).sum(2)
        combined = torch.cat((p, context), -1)
        news_present = mask.any(-1, keepdim=True)
        fused = p + news_present.to(p.dtype) * torch.sigmoid(self.news_gate(combined)) * self.fusion(combined)

        edge = self.relation_score(relation).squeeze(-1)
        # Missing relationships must contribute zero, even if
        # the learned relation_score layer has a nonzero bias.
        edge = edge * relation.abs().sum(dim=-1).gt(0).to(edge.dtype)
        edge = edge - torch.diag_embed(
            torch.diagonal(edge, dim1=-2, dim2=-1)
        )
        if edge.ndim == 2:
            edge = edge.unsqueeze(0).expand(B, -1, -1)
        if asset_mask is None:
            asset_mask = torch.ones((B, S), device=market.device, dtype=torch.bool)
        valid = asset_mask.bool()
        adj = edge * valid.unsqueeze(1) * valid.unsqueeze(2)
        adj = adj / adj.abs().sum(-1, keepdim=True).clamp_min(1.0)
        neighbours = torch.bmm(adj, fused)
        gate = torch.sigmoid(self.graph_gate(torch.cat((fused, neighbours), -1)))
        prediction = self.forecast_head(fused + gate * neighbours)
        return {'return_1d': prediction[..., 0], 'return_5d': prediction[..., 1],
                'direction_logit': prediction[..., 2], 'log_variance': prediction[..., 3].clamp(-10, 5)}


def make_optimizer_v7(model, price_lr=3e-4, news_lr=1e-4, head_lr=3e-4,
                      graph_lr=2e-4, weight_decay=.01):
    groups = [
        {'params': list(model.price_projection.parameters()) + [model.price_positions] +
                   list(model.price_encoder.parameters()), 'lr': price_lr, 'label': 'price'},
        {'params': list(model.news_projection.parameters()) +
                   list(model.news_query.parameters()) + list(model.news_key.parameters()) +
                   list(model.news_value.parameters()) + list(model.news_gate.parameters()),
         'lr': news_lr, 'label': 'news'},
        {'params': list(model.relation_score.parameters()) + list(model.graph_gate.parameters()),
         'lr': graph_lr, 'label': 'graph'},
        {'params': list(model.fusion.parameters()) + list(model.forecast_head.parameters()),
         'lr': head_lr, 'label': 'head'},
    ]
    ids = [id(p) for group in groups for p in group['params']]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters()}:
        raise AssertionError('All trainable parameters must be assigned once')
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def portfolio_loss(pred, r1, r5, mask, relative_weight=.5,
                   rank_weight=.003, horizon_weight=.1, direction_weight=.002,
                   pair_threshold=.002, pair_scale=.025):
    """Point-in-time supervised: future returns appear ONLY as loss targets.

    Each batch row holds all stocks from one date. Pairwise ranking compares
    within a date, never across dates. The ranking term does not use 2022/2023.
    """
    if pair_scale <= 0:
        raise ValueError('pair_scale must be positive')
    p = pred['return_1d'].float()
    p5 = pred['return_5d'].float()
    y = r1.float()
    y5 = r5.float()
    m = mask.bool() & torch.isfinite(y) & torch.isfinite(y5)
    if not bool(m.any()):
        raise ValueError('No valid labels')
    raw = (p[m] - y[m]).square().mean()
    n = m.sum(-1, keepdim=True).clamp_min(1)
    pm = (p * m).sum(-1, keepdim=True) / n
    ym = (y * m).sum(-1, keepdim=True) / n
    relative = ((p - pm - (y - ym))[m]).square().mean()
    h5 = F.smooth_l1_loss(p5[m], y5[m])
    direction = F.binary_cross_entropy_with_logits(pred['direction_logit'][m].float(), (y[m] > 0).float())

    # Each unordered pair appears once; discard label ties and tiny differences.
    S = y.shape[-1]
    upper = torch.triu(torch.ones((S, S), dtype=torch.bool, device=y.device), diagonal=1)
    valid_pairs = m.unsqueeze(2) & m.unsqueeze(1) & upper.unsqueeze(0)
    ydiff = y.unsqueeze(2) - y.unsqueeze(1)
    valid_pairs = valid_pairs & (ydiff.abs() >= pair_threshold)
    if bool(valid_pairs.any()):
        pdiff = (p.unsqueeze(2) - p.unsqueeze(1)) / pair_scale
        rank = F.binary_cross_entropy_with_logits(pdiff[valid_pairs], (ydiff[valid_pairs] > 0).float())
    else:
        rank = p.sum() * 0.0
    total = raw + relative_weight * relative + rank_weight * rank + horizon_weight * h5 + direction_weight * direction
    return total, {'mse': raw.detach(), 'relative': relative.detach(), 'pair_bce': rank.detach()}
