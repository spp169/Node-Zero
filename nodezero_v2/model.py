"""Node Zero v2 reference architecture. Input data MUST be point-in-time aligned.

Input:
 market [B,S,T,F], news [B,S,N,768], news_mask [B,S,N],
 relation [S,S,3] (competition, supplier/customer, sector), asset_mask [B,S].
Outputs: next-1-day log return, 5-day log return, direction logit, log variance.
This is untrained reference code, not a validated financial forecasting model.
"""
import torch
from torch import nn


class NodeZeroV2(nn.Module):
    def __init__(self, market_features=16, news_features=768, hidden=128,
                 heads=4, layers=2, relation_features=3, max_history=128):
        super().__init__()
        self.price_projection = nn.Linear(market_features, hidden)
        self.price_positions = nn.Parameter(torch.zeros(1, 1, max_history, hidden))
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads,
                                            dim_feedforward=hidden*4,
                                            dropout=0.1, batch_first=True,
                                            norm_first=True)
        self.price_encoder = nn.TransformerEncoder(layer, num_layers=layers,
                                                    enable_nested_tensor=False)
        self.news_projection = nn.Sequential(nn.Linear(news_features, hidden),
                                              nn.LayerNorm(hidden), nn.GELU())
        self.news_query = nn.Linear(hidden, hidden)
        self.news_key = nn.Linear(hidden, hidden)
        self.news_value = nn.Linear(hidden, hidden)
        self.fusion = nn.Sequential(nn.Linear(hidden * 2, hidden),
                                    nn.LayerNorm(hidden), nn.GELU())
        # Relations are deliberately *not* hard-coded negative for competitors.
        # Learned edge scores can become positive, negative or zero by context.
        self.relation_score = nn.Linear(relation_features, 1, bias=False)
        self.graph_gate = nn.Linear(hidden * 2, hidden)
        self.forecast_head = nn.Linear(hidden, 4)
        self.hidden = hidden

    def forward(self, market, news, news_mask, relation, asset_mask=None):
        B, S, T, F = market.shape
        if T > self.price_positions.shape[2]:
            raise ValueError('History longer than configured max_history')
        if relation.shape != (S, S, 3):
            raise ValueError('Expected [S,S,3] relation tensor')
        if news.shape[:2] != (B,S) or news.shape[-1] != self.news_projection[0].in_features:
            raise ValueError('Unexpected news shape')
        if news_mask.shape != news.shape[:3]:
            raise ValueError('news_mask shape mismatch')
        h = self.price_projection(market) + self.price_positions[:, :, :T]
        p = self.price_encoder(h.reshape(B*S,T,self.hidden))[:,-1].reshape(B,S,self.hidden)
        n = self.news_projection(news)
        scores = (self.news_query(p).unsqueeze(2) * self.news_key(n)).sum(-1) / (self.hidden ** 0.5)
        mask = news_mask.bool()
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
        weights = weights / weights.sum(dim=-1,keepdim=True).clamp_min(1e-8)
        context = (weights.unsqueeze(-1) * self.news_value(n)).sum(dim=2)
        fused = self.fusion(torch.cat((p,context),dim=-1))
        edge = self.relation_score(relation).squeeze(-1)
        edge = edge - torch.diag_embed(torch.diagonal(edge))  # self links not counted
        if asset_mask is None:
            asset_mask = torch.ones(B,S,device=market.device,dtype=torch.bool)
        valid = asset_mask.bool()
        adj = edge.unsqueeze(0).expand(B,-1,-1) * valid.unsqueeze(1) * valid.unsqueeze(2)
        # Normalize absolute edge strength to avoid exploding activations.
        adj = adj / adj.abs().sum(-1,keepdim=True).clamp_min(1.0)
        neighbours = torch.bmm(adj,fused)
        gate = torch.sigmoid(self.graph_gate(torch.cat((fused,neighbours),dim=-1)))
        mixed = fused + gate * neighbours
        prediction = self.forecast_head(mixed)
        return {'return_1d':prediction[...,0], 'return_5d':prediction[...,1],
                'direction_logit':prediction[...,2],
                'log_variance':prediction[...,3].clamp(-10,5)}


def make_optimizer(model, price_lr=3e-4, news_lr=1e-4, graph_lr=2e-4,
                   head_lr=3e-4, weight_decay=0.01):
    groups = [
        {'params':list(model.price_projection.parameters()) +
                  [model.price_positions] + list(model.price_encoder.parameters()),'lr':price_lr},
        {'params':list(model.news_projection.parameters()) +
                  list(model.news_query.parameters()) + list(model.news_key.parameters()) +
                  list(model.news_value.parameters()),'lr':news_lr},
        {'params':list(model.relation_score.parameters()) +
                  list(model.graph_gate.parameters()),'lr':graph_lr},
        {'params':list(model.fusion.parameters()) +
                  list(model.forecast_head.parameters()),'lr':head_lr},
    ]
    ids = [id(p) for g in groups for p in g['params']]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters()}:
        raise AssertionError('Optimizer groups must contain all trainable parameters exactly once')
    return torch.optim.AdamW(groups,weight_decay=weight_decay)


def multitask_loss(pred, returns_1d, returns_5d, mask, direction_weight=.2,
                   horizon_weight=.5):
    """Returns must be computed from the same executable prediction cutoffs."""
    import torch.nn.functional as F
    mask = mask.bool() & torch.isfinite(returns_1d) & torch.isfinite(returns_5d)
    if not mask.any():
        raise ValueError('No valid targets')
    r1, r5 = returns_1d[mask], returns_5d[mask]
    p1, p5 = pred['return_1d'][mask], pred['return_5d'][mask]
    logv = pred['log_variance'][mask]
    nll = .5*(torch.exp(-logv)*(p1-r1).square()+logv)
    return (nll.mean() + horizon_weight*F.smooth_l1_loss(p5,r5) +
            direction_weight*F.binary_cross_entropy_with_logits(
                pred['direction_logit'][mask],(r1>0).float()))
